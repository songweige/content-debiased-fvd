"""Generate paired UCF motion blur with explicit ImageNet-C angles."""

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.storage import ROOT, provenance, repo_path

LEVELS = {1: (10, 3), 2: (15, 5), 3: (15, 8), 4: (15, 12), 5: (20, 15)}
MODES = ('S', 'ST')
ANGLE = (-45., 45.)
FRAMES = (0, 5, 10, 15)
PREVIEW = 4
GIF_LEVELS = (1, 3, 5)
SOURCE = ROOT / 'result/ucf101_clean/data/clips_seed0.npy'
DEST = ROOT / 'result/reproduction/data'


def backend():
    from imagecorruptions.corruptions import _motion_blur
    signature = inspect.signature(_motion_blur)
    signature.bind(None, radius=10, sigma=3, angle=0)
    print(f'imagecorruptions._motion_blur{signature}', flush=True)
    return _motion_blur


def sample_angles(n, frames, mode, severity, seed):
    rng = np.random.default_rng([seed, MODES.index(mode), severity])
    return rng.uniform(*ANGLE, size=n if mode == 'S' else (n, frames))


def corrupt_clip(clip, angles, severity, blur):
    """Apply one angle per clip or per frame at native resolution."""
    radius, sigma = LEVELS[severity]
    result = np.empty_like(clip)
    for i, angle in enumerate(np.broadcast_to(angles, (len(clip),))):
        x = blur(clip[i], radius=radius, sigma=sigma, angle=float(angle))
        result[i] = np.rint(np.clip(x, 0, 255)).astype(np.uint8)
    return result


def grid(rows, path):
    h, w = rows[0].shape[1:3]
    image = Image.new('RGB', (80 + len(FRAMES)*w, 24 + len(rows)*h), 'white')
    draw = ImageDraw.Draw(image)
    for j, t in enumerate(FRAMES):
        draw.text((80+j*w, 4), f'frame {t}', fill='black')
        for i, row in enumerate(rows):
            if j == 0:
                draw.text((4, 24+i*h+h//2), f'sev {i}' if i else 'clean', fill='black')
            image.paste(Image.fromarray(row[t]), (80+j*w, 24+i*h))
    image.save(path)


def previews(clean, variants, directory):
    for i, clip in enumerate(clean):
        for mode in MODES:
            rows = [clip] + [variants[mode, k][i] for k in LEVELS]
            grid(rows, directory / f'clip{i}_{mode}.png')
        for k in GIF_LEVELS:
            panels = np.concatenate([clip, variants['S', k][i], variants['ST', k][i]], axis=2)
            frames = [Image.fromarray(x) for x in panels]
            frames[0].save(directory / f'clip{i}_sev{k}.gif', save_all=True,
                           append_images=frames[1:], duration=100, loop=0)


def generate(source, dest, seed, preview):
    manifest = source.with_suffix('.json')
    meta = json.loads(manifest.read_text())
    clean = np.load(source, mmap_mode='r', allow_pickle=False)
    if (clean.dtype != np.uint8 or clean.ndim != 5 or clean.shape[-1] != 3
            or min(clean.shape) < 1 or list(clean.shape) != meta['shape']):
        raise ValueError('Expected uint8 BTHWC RGB matching the input manifest')
    if preview and (len(clean) < PREVIEW or clean.shape[1] <= max(FRAMES)):
        raise ValueError('Preview requires four clips with at least 16 frames')
    dest.mkdir(parents=True, exist_ok=True)
    pairs = [(m, k) for m in MODES for k in LEVELS]
    names = {(m, k): f'{m}_sev{k}_seed{seed}' for m, k in pairs}
    targets = [dest / 'preview'] if preview else [
        dest / (name + ext) for name in names.values() for ext in ('.npy', '.json')]
    for target in targets:
        if target.exists():
            raise FileExistsError(target)
    blur = backend()
    clips = clean[:PREVIEW] if preview else clean
    common = dict(provenance(), seed=seed, model=None, clips=len(clips),
                  frames=clips.shape[1], resolution=clips.shape[2], shape=list(clips.shape),
                  dtype='uint8', layout='BTHWC', inputs=[repo_path(source), repo_path(manifest)],
                  config=dict(levels=LEVELS, angle_range_degrees=ANGLE, preview=preview,
                              rng='default_rng([seed, mode_index (S=0, ST=1), severity])',
                              implementation='imagecorruptions.corruptions._motion_blur',
                              conversion='clip to [0,255], rint, uint8', resize=False))
    variants, records = {}, {}
    start = perf_counter()
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for mode, k in pairs:
            name = names[mode, k]
            angles = sample_angles(len(clips), clips.shape[1], mode, k, seed)
            output = np.lib.format.open_memmap(stage / (name + '.npy'), mode='w+',
                                               dtype=np.uint8, shape=clips.shape)
            for i, clip in enumerate(clips):
                output[i] = corrupt_clip(clip, angles[i], k, blur)
                if (i + 1) % 128 == 0:
                    print(name, i + 1, '/', len(clips), flush=True)
            output.flush()
            record = dict(mode=mode, severity=k, radius=LEVELS[k][0], sigma=LEVELS[k][1],
                          angles=angles.tolist())
            if preview:
                variants[mode, k] = output.copy()
                records[name] = record
            else:
                (stage / (name + '.json')).write_text(json.dumps(dict(common, **record)) + '\n')
            del output
            print(name, 'complete', flush=True)
        if preview:
            elapsed = perf_counter() - start
            print(f'Estimated full processing: {elapsed * len(clean) / len(clips) / 60:.1f} min')
            folder = stage / 'preview'
            folder.mkdir()
            previews(clips, variants, folder)
            (folder / 'preview.json').write_text(json.dumps(dict(common, variants=records)) + '\n')
            folder.rename(dest / 'preview')
            return
        for path in targets:
            os.link(stage / path.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=DEST, help='Data directory')
    parser.add_argument('--seed', type=int, default=0)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preview', action='store_true', help='Only preview the first four clips')
    group.add_argument('--full', action='store_true', help='Generate all ten arrays after preview approval')
    args = parser.parse_args()
    generate(args.input, args.out, args.seed, args.preview)


if __name__ == '__main__':
    main()
