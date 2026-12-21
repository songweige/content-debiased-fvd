"""Time VideoMAEv2 extraction on a small sample of UCF-101 or unblurred Simple clips."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DIM = 1408


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("simple", "ucf"), default="simple",
                        help="Simple alpha0 or clean UCF-101 for reproduction")
    parser.add_argument("--seed", type=int, default=0, help="input dataset seed")
    parser.add_argument("--clips", type=int, default=32, help="Timed clips after warm-up")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2, help="Untimed batches")
    args = parser.parse_args()
    batch = args.batch_size
    if min(batch, args.clips, args.warmup) < 1:
        parser.error("clips, batch_size and warmup must be positive")
    if args.dataset == "ucf":
        path = ROOT / f"result/ucf101_clean/data/clips_seed{args.seed}.npy"
    else:
        path = ROOT / f"result/extension/data/simple_alpha0_seed{args.seed}.npy"
    if not path.is_file():
        parser.error(f"Missing {path.relative_to(ROOT)}")
    meta = json.loads(path.with_suffix(".json").read_text())
    videos = np.load(path, mmap_mode="r")
    if (videos.dtype != np.uint8 or videos.shape != (meta["clips"], 16, 128, 128, 3)
            or meta["seed"] != args.seed or (args.dataset == "simple" and
            (meta.get("condition"), meta.get("dataset")) != ("alpha0", "simple"))):
        parser.error("Unexpected clip array or manifest")
    start = args.warmup * batch
    stop = start + args.clips
    if stop > len(videos):
        parser.error("Warm-up and timed clips exceed the available sample")

    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable, check CUDA_VISIBLE_DEVICES")
    from cdfvd.third_party.VideoMAEv2.utils import load_videomae_model, preprocess_videomae

    device = torch.device("cuda:0")
    print(f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')} GPU={torch.cuda.get_device_name(0)}")
    print(f"{path.name} batch={batch} fp32. Loading model (first run may download weights)...")
    t0 = perf_counter()
    model = load_videomae_model(device).eval()
    torch.cuda.synchronize()
    print(f"Model setup including any download: {perf_counter()-t0:.2f} s")

    def extract(i, end):
        x = preprocess_videomae(videos[i:end].copy()).to(device)
        return model.forward_features(x).cpu().numpy()

    with torch.inference_mode():
        t0 = perf_counter()
        for i in range(0, start, batch):
            extract(i, i + batch)
        torch.cuda.synchronize()
        print(f"Warm-up: {perf_counter()-t0:.2f} s ({start} clips)")
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        features = np.concatenate([extract(i, min(i + batch, stop))
                                   for i in range(start, stop, batch)])
        torch.cuda.synchronize()
        elapsed = perf_counter() - t0
    if features.shape != (args.clips, DIM) or not np.isfinite(features).all():
        raise ValueError(f"Invalid VideoMAEv2 features: {features.shape}")
    rate = args.clips / elapsed
    print(f"Features: {features.shape} {features.dtype}, finite")
    print(f"Extraction: {elapsed:.2f} s, {rate:.2f} clips/s including preprocessing and transfers")
    print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    if args.dataset == "ucf":
        estimates = [("Clean + S/ST", 11), ("Including frozen", 12)]
    else:
        estimates = [("Simple", 7), ("All three environments", 21)]
    for label, sets in estimates:
        print(f"{label} seed {args.seed} extraction estimate: {sets*len(videos)/rate/60:.1f} min")


if __name__ == "__main__":
    main()
