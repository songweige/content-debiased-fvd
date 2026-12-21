"""Extract I3D logits from a single memory-mapped clip set."""

import argparse
import json
import shlex
from pathlib import Path

import numpy as np

from project.features import I3D_DIM, extract_i3d, load_i3d, save_features
from project.storage import provenance, repo_path


def validate(source, out, batch_size, seed=None):
    if batch_size < 1 or source.suffix != '.npy' or out.name.endswith(('.npy', '.json')):
        raise ValueError('Use a positive batch size, .npy input and extensionless output basename')
    for suffix in ('.npy', '.json'):
        target = Path(str(out) + suffix)
        if target.exists():
            raise FileExistsError(target)
    manifest = json.loads(source.with_suffix('.json').read_text())
    clips = np.load(source, mmap_mode='r', allow_pickle=False)
    if (clips.ndim != 5 or clips.shape[-1] != 3 or min(clips.shape) < 1
            or clips.dtype != np.uint8):
        raise ValueError('Expected nonempty uint8 (N,T,H,W,3)')
    if type(manifest.get('seed')) is not int or seed is not None and seed != manifest['seed']:
        raise ValueError('Missing or inconsistent input seed')
    if 'shape' in manifest and manifest['shape'] != list(clips.shape):
        raise ValueError('Manifest shape mismatch')
    return clips, manifest['seed']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path,
                        help='Extensionless file basename for .npy and .json')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, help='Optional check against the input seed')
    args = parser.parse_args()
    clips, seed = validate(args.input, args.out, args.batch_size, args.seed)
    n, frames, h, w, _ = clips.shape
    resolution = h if h == w else [h, w]
    model = load_i3d(args.device)
    feats = np.empty((n, I3D_DIM), dtype=np.float32)
    size = args.batch_size
    for start in range(0, n, size):
        batch = clips[start:start + size].copy()
        feats[start:start + size] = extract_i3d(batch, model, batch_size=size)
        print(f'Batch {start // size + 1}/{(n + size - 1) // size}', flush=True)
    meta = provenance()
    meta['command'] = shlex.join(['python', '-m', 'project.extract_latents',
                                  *shlex.split(meta['command'])[2:]])
    meta.update(model='i3d_logits_400', seed=seed, clips=n, frames=frames,
                resolution=resolution, shape=list(feats.shape), dtype='float32',
                inputs=[repo_path(args.input), repo_path(args.input.with_suffix('.json'))],
                config=dict(batch_size=size, device=args.device, input_shape=list(clips.shape),
                            resolution=resolution, frames=frames,
                            seed_source='Copied from input JSON. No random sampling during extraction.'))
    save_features(args.out, feats, meta)


if __name__ == '__main__':
    main()
