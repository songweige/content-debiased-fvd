"""Reproduce UCF-101 motion blur FVD with VideoMAEv2-SSv2."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project.features import fvd, load_features, save_features
from project.storage import provenance, repo_path

OUT = ROOT / "result/reproduction"
MODEL = "videomaev2_giant_ssv2"
SHAPE = (2048, 16, 128, 128, 3)
DIM = 1408
BLUR = [f"{mode}_sev{k}" for k in range(1, 6) for mode in ("S", "ST")]
HEADER = "condition seed metric value reference_input evaluated_input input_type".split()


def source(name, seed):
    if name == "clean":
        return ROOT / f"result/ucf101_clean/data/clips_seed{seed}.npy"
    return OUT / f"data/{name}_seed{seed}.npy"


def target(name, seed):
    return OUT / f"latent/videomae_{name}_seed{seed}.npy"


def inputs(path):
    return [repo_path(path), repo_path(path.with_suffix(".json"))]


def checked_features(x):
    if x.shape != (SHAPE[0], DIM) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"Invalid VideoMAE features: {x.shape} {x.dtype}")
    return x


def cached(name, seed):
    path = target(name, seed)
    x, meta = load_features(path)
    if (meta["model"], meta["seed"], meta["inputs"]) != (MODEL, seed, inputs(source(name, seed))):
        raise ValueError(f"Incompatible cache: {path}")
    return checked_features(x)


def encoder(args):
    import torch
    from cdfvd.third_party.VideoMAEv2.utils import load_videomae_model, preprocess_videomae

    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0))
    model = load_videomae_model(device).eval()

    @torch.inference_mode()
    def encode(batch):
        x = preprocess_videomae(batch.copy()).to(device)
        return model.forward_features(x).cpu().numpy()

    if not args.batch_size:
        clips = np.load(source("clean", args.seed), mmap_mode="r")
        rates = {}
        for size in (1, 4):
            try:
                encode(clips[:size])
                start = perf_counter()
                for i in range(0, 16, size):
                    encode(clips[i:i+size])
                rates[size] = 16 / (perf_counter() - start)
                print(f"batch={size}: {rates[size]:.2f} clips/s")
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                print("Batch 4 out of memory, using 1")
                torch.cuda.empty_cache()
        args.batch_size = max(rates, key=rates.get)
    print("Selected batch:", args.batch_size)
    return encode


def extract(name, args, encode, info):
    path = source(name, args.seed)
    videos = np.load(path, mmap_mode="r")
    feats = np.empty((len(videos), DIM), dtype=np.float32)
    start = perf_counter()
    for i in range(0, len(videos), args.batch_size):
        end = min(i + args.batch_size, len(videos))
        batch = encode(videos[i:end])
        if batch.shape != (end-i, DIM) or batch.dtype != np.float32:
            raise ValueError(f"Invalid encoder output: {batch.shape} {batch.dtype}")
        feats[i:end] = batch
        if end == len(videos) or end // 128 > i // 128:
            print(f"{name} {end}/{len(videos)} {end/(perf_counter()-start):.2f} clips/s")
    meta = dict(info, model=MODEL, seed=args.seed, inputs=inputs(path),
                frames=SHAPE[1], resolution=SHAPE[2], clips=len(videos),
                config=dict(batch_size=args.batch_size, device="cuda:0", dtype="float32",
                            input_shape=SHAPE, dimension=DIM, condition=name,
                            checkpoint="vit_g_hybrid_pt_1200e_ssv2_ft.pth"))
    save_features(target(name, args.seed), checked_features(feats), meta)
    print(name, "saved")


def report(names, seed, info, prefix):
    ref = cached("clean", seed)
    scores = {}
    for name in names:
        value = fvd(ref, cached(name, seed))
        if not np.isfinite(value):
            raise ValueError(f"Invalid FVD: {name}")
        scores[name] = value
        print(name, "FVD", value)
    result = dict(info, seed=seed, model=MODEL, config={"covariance": "1/N"},
                  inputs=[repo_path(target(n, seed)) for n in ["clean", *names]],
                  scores=scores)
    if names == BLUR:
        s, st = [float(np.mean([scores[f"{m}_sev{k}"] for k in range(1, 6)]))
                 for m in ("S", "ST")]
        result.update(S=s, ST=st, change_pct=100*(st-s)/s,
                      paper=dict(S=277.10, ST=868.31, change_pct=213.4))
        print(f"VideoMAE S={s:.2f} ST={st:.2f} change={result['change_pct']:+.2f}%")
        print("Paper S=277.10 ST=868.31 change=+213.4%")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".csv").open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(HEADER)
        for name, value in scores.items():
            writer.writerow([name, seed, "FVD", value, repo_path(target("clean", seed)),
                             repo_path(target(name, seed)), "latent"])
    with prefix.with_suffix(".json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0, help="0 benchmarks batches 1 and 4")
    parser.add_argument("--include-frozen", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse validated completed sets")
    args = parser.parse_args()
    if args.batch_size < 0:
        parser.error("batch_size must be nonnegative")
    info = provenance()
    encode = None
    groups = [("videomae", BLUR)]
    if args.include_frozen:
        groups.append(("videomae_frozen", ["frozen"]))
    for label, names in groups:
        prefix = OUT / f"stats/{label}_seed{args.seed}"
        if any(prefix.with_suffix(ext).exists() for ext in (".csv", ".json")):
            if args.resume and all(prefix.with_suffix(ext).is_file() for ext in (".csv", ".json")):
                record = json.loads(prefix.with_suffix(".json").read_text())
                if (record["model"] == MODEL and record["seed"] == args.seed
                        and set(record["scores"]) == set(names)):
                    print("Already reported:", prefix.name)
                    continue
            raise FileExistsError(prefix)
        pending = []
        for name in ["clean", *names]:
            path = source(name, args.seed)
            data = np.load(path, mmap_mode="r")
            meta = json.loads(path.with_suffix(".json").read_text())
            if data.shape != SHAPE or data.dtype != np.uint8 or meta["seed"] != args.seed:
                raise ValueError(f"Unexpected input: {path}")
            dest = target(name, args.seed)
            if dest.exists() or dest.with_suffix(".json").exists():
                if not args.resume and not (name == "clean" and label == "videomae_frozen"):
                    raise FileExistsError(dest)
                cached(name, args.seed)
                print("Reusing", name)
            else:
                pending.append(name)
        if pending and encode is None:
            encode = encoder(args)
        for name in pending:
            extract(name, args, encode, info)
        report(names, args.seed, info, prefix)
    print("VideoMAE complete")


if __name__ == "__main__":
    main()
