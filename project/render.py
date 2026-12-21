"""Render paired projectile motion, with separate preview and inference commands."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.storage import ROOT, provenance, repo_path
from project.features import extract_i3d, load_features, load_i3d, save_features

OUT = ROOT / 'result/extension'
BALL = ROOT / 'assets/basketball.png'
UCF = ROOT / 'result/ucf101_clean/data/clips_seed1.npy'
SEEDS = {'simple': 5, 'tennis': 3, 'asphalt': 3}
INDEX = {'tennis': 13, 'asphalt': 47}
N, SIZE, G = 1024, 128, 1.5
T = np.linspace(0, 1, 16)
ALPHAS = {'alpha0': 0., 'alpha025': .25, 'alpha05': .5, 'alpha1': 1., 'alpha4': 4.}
BOUNDS = dict(x0=(.10, .30), vx=(.40, .80), y_init=(.12, .42), vy0=(.55, .95),
              radius_px=(6., 10.), gray=(22, 49))
SHAPE = (N, len(T), SIZE, SIZE, 3)


def conditions(seed, all_alpha4=False):
    return ['R', *[k for k in ALPHAS if all_alpha4 or seed == 0 or k != 'alpha4'], 'blur']


def trajectory(state, alpha, t=T):
    x0, vx, y0, vy = state[:4]
    return (x0 + vx*t, y0 + vy*t - G*t*t/2
            + alpha*G/(4*np.pi**2)*(1-np.cos(2*np.pi*t)))


def sample(seed, reference=False, count=N):
    rng = np.random.default_rng([seed, int(reference)])
    states = []
    while len(states) < count:
        state = [rng.uniform(*BOUNDS[key]) for key in list(BOUNDS)[:5]]
        state.append(int(rng.integers(*BOUNDS['gray'])))
        x0, vx, y0, vy, radius, _ = state
        margin = (radius + 4) / SIZE
        # The normal parabola bounds y below at its endpoints. Its vertex
        # plus the largest possible perturbation bounds all continuous paths.
        if (margin <= x0 and x0 + vx <= 1-margin and min(y0, y0+vy-G/2) >= margin
                and y0 + vy**2/(2*G) + 2*G/np.pi**2 <= 1-margin):
            states.append(state)
    return states


def background(dataset, source=UCF):
    if dataset == 'simple':
        return None
    clips = np.load(source, mmap_mode='r')
    if clips.shape[1:] != SHAPE[1:] or clips.dtype != np.uint8:
        raise ValueError('Expected seed 1 uint8 clips of shape (N,16,128,128,3)')
    return clips[INDEX[dataset], 0].copy()


def ball_image():
    with Image.open(BALL) as image:
        rgba = image.convert('RGBA')
        return rgba.crop(rgba.getchannel('A').getbbox()).convert('RGBa')


def render_clip(state, condition, bg, ball):
    """Resample premultiplied RGBA at floating-point positions before blending."""
    radius, gray = state[4:]
    x, y = trajectory(state, ALPHAS.get(condition, 0.))
    side = int(np.ceil(2*radius)) + 4
    sprite = ball.resize((side, side), Image.Resampling.LANCZOS)
    scale = side / (2*radius)
    clip = np.empty(SHAPE[1:], dtype=np.uint8)
    clip[:] = gray if bg is None else bg
    for frame, cx, cy in zip(clip, SIZE*x, SIZE*(1-y)):
        left, top = int(np.floor(cx-radius))-1, int(np.floor(cy-radius))-1
        affine = (scale, 0, (left-cx+radius)*scale, 0, scale, (top-cy+radius)*scale)
        patch = np.asarray(sprite.transform((side, side), Image.Transform.AFFINE, affine,
                                             Image.Resampling.BILINEAR), dtype=np.float32)
        roi = frame[top:top+side, left:left+side]
        mixed = patch[:, :, :3] + roi * (1 - patch[:, :, 3:] / 255)
        roi[:] = np.rint(mixed.clip(0, 255))
    if condition == 'blur':
        clip = np.rint(gaussian_filter(clip.astype(np.float32), (0, 1, 1, 0))).astype(np.uint8)
    return clip


def preview(folder, states, bg, ball):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True)
    for i, state in enumerate(states[:4]):
        clips = {k: render_clip(state, k, bg, ball) for k in [*ALPHAS, 'blur']}
        canvas = Image.new('RGB', (90+4*SIZE, 24+6*SIZE), 'white')
        draw = ImageDraw.Draw(canvas)
        fig, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
        for j, t in enumerate((0, 5, 10, 15)):
            draw.text((90+j*SIZE, 4), f'frame {t}', fill='black')
        for row, (key, clip) in enumerate(clips.items()):
            label = 'blur' if key == 'blur' else f'alpha={ALPHAS[key]:g}'
            draw.text((4, 24+row*SIZE+60), label, fill='black')
            for j, t in enumerate((0, 5, 10, 15)):
                canvas.paste(Image.fromarray(clip[t]), (90+j*SIZE, 24+row*SIZE))
            if key in ALPHAS:
                ax.plot(T, trajectory(state, ALPHAS[key])[1], '.-', label=label)
        canvas.save(folder / f'clip{i}.png')
        ax.set(xlabel='Normalized time', ylabel='Height (upward positive)')
        ax.legend(fontsize=8)
        fig.savefig(folder / f'height{i}.png')
        plt.close(fig)
        frames = [Image.fromarray(frame) for frame in np.concatenate([clips[k] for k in ALPHAS], axis=2)]
        frames[0].save(folder / f'clip{i}.gif', save_all=True, append_images=frames[1:], duration=100, loop=0)


def manifest(dataset, seed, key, states, batch, device):
    inputs = [repo_path(BALL)]
    if dataset in INDEX:
        inputs.append(repo_path(UCF))
    return dict(provenance(), seed=seed, dataset=dataset, condition=key,
                inputs=inputs, frames=len(T), clips=len(states), resolution=SIZE,
                background=dict(clip=INDEX.get(dataset), frame=0) if dataset in INDEX else 'gray',
                state_columns=list(BOUNDS), states=states,
                config=dict(tau=T.tolist(), g=G, alpha=ALPHAS.get(key, 0.),
                            blur_sigma_px=int(key == 'blur'), ranges=BOUNDS,
                            rng=[seed, int(key == 'R')], batch_size=batch, device=device))


def generate(dataset, seed, key, states, bg, ball, model, batch, device):
    stem = f'{dataset}_{key}_seed{seed}'
    data = OUT / 'data' / (stem + '.npy')
    latent = OUT / 'latent' / ('i3d_' + stem + '.npy')
    meta = manifest(dataset, seed, key, states, batch, device)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        temp = Path(tmp)
        video = None
        if seed == 0:
            video = np.lib.format.open_memmap(temp / data.name, mode='w+', dtype='uint8', shape=SHAPE)
        features = []
        for i in range(0, len(states), batch):
            chunk = np.stack([render_clip(s, key, bg, ball) for s in states[i:i+batch]])
            if video is not None:
                video[i:i+len(chunk)] = chunk
            features.append(extract_i3d(chunk, model, batch))
        if video is not None:
            video.flush()
            del video
            (temp / data.with_suffix('.json').name).write_text(json.dumps(dict(
                meta, model=None, dtype='uint8', shape=SHAPE, layout='BTHWC')))
            meta['inputs'] = [repo_path(data), repo_path(data.with_suffix('.json'))]
        feats = np.concatenate(features)
        save_features(temp / latent.name, feats, dict(meta, model='i3d_logits_400',
                                                      dtype='float32', shape=feats.shape))
        for path in ([data, latent] if seed == 0 else [latent]):
            path.parent.mkdir(parents=True, exist_ok=True)
            for target in (path, path.with_suffix('.json')):
                target.hardlink_to(temp / target.name)
    print(stem, 'complete', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=[*SEEDS, 'all'], default='all')
    parser.add_argument('--seed', type=int, help='Default: all planned seeds, preview uses 0')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--complete-alpha4', action='store_true',
                        help='Add missing nonzero-seed alpha4 latents to an existing run')
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ('check', 'preview', 'full'):
        mode.add_argument('--' + action, action='store_true')
    args = parser.parse_args()
    datasets = list(SEEDS) if args.dataset == 'all' else [args.dataset]
    if args.batch_size < 1 or (args.seed is not None and not 0 <= args.seed < min(SEEDS[d] for d in datasets)):
        parser.error('Invalid batch size or seed for selected datasets')
    jobs = [(d, s) for d in datasets for s in
            ([args.seed] if args.seed is not None else [0] if args.preview else range(SEEDS[d]))]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.complete_alpha4:
        if args.preview or args.seed == 0:
            parser.error('--complete-alpha4 requires --check or --full and nonzero seeds')
        pending = []
        for d, s in jobs:
            if not s:
                continue
            states = sample(s)
            for key in ('alpha0', 'alpha4'):
                path = OUT / 'latent' / f'i3d_{d}_{key}_seed{s}.npy'
                if key == 'alpha4' and not path.exists() and not path.with_suffix('.json').exists():
                    pending.append((d, s))
                    break
                feats, meta = load_features(path)
                if (feats.shape != (N, 400) or not np.isfinite(feats).all()
                        or meta['model'] != 'i3d_logits_400' or meta['condition'] != key
                        or meta['dataset'] != d or meta['seed'] != s or meta['states'] != states):
                    raise ValueError(f'Incompatible paired features: {path}')
        jobs = pending
        print(f'Pending alpha4 sets: {len(jobs)}', flush=True)
        if not jobs:
            return

    def keys(seed):
        return ['alpha4'] if args.complete_alpha4 else conditions(seed)

    required = sum(len(keys(s)) * (N*400*4 + (int(np.prod(SHAPE)) if s == 0 else 0))
                   for _, s in jobs) if not args.preview else 0
    free = shutil.disk_usage(OUT).free
    print(f'{OUT.resolve()} | arrays {required/2**30:.2f} GiB | free {free/2**30:.2f} GiB', flush=True)
    if free < required + 2**30:
        raise OSError('Insufficient space including 1 GiB reserve')
    ball = ball_image()
    backgrounds = {d: background(d) for d in datasets}
    for d, s in jobs:
        if args.preview:
            targets = [OUT / 'data/preview' / f'{d}_seed{s}']
        else:
            targets = [OUT / folder / f'{prefix}{d}_{key}_seed{s}.{ext}'
                       for key in keys(s) for ext in ('npy', 'json')
                       for folder, prefix in [('latent', 'i3d_'), ('data', '')] if s == 0 or prefix]
        for path in targets:
            if path.exists():
                raise FileExistsError(path)
    if args.check:
        return
    model = None if args.preview else load_i3d(args.device)
    for d, s in jobs:
        states = sample(s, count=4 if args.preview else N)
        if args.preview:
            folder = OUT / 'data/preview' / f'{d}_seed{s}'
            preview(folder, states, backgrounds[d], ball)
            (folder / 'preview.json').write_text(json.dumps(manifest(d, s, 'preview', states, None, 'cpu')))
            continue
        for key in keys(s):
            generate(d, s, key, sample(s, True) if key == 'R' else states,
                     backgrounds[d], ball, model, args.batch_size, args.device)


if __name__ == '__main__':
    main()
