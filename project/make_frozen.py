"""Freeze each clean clip at its first frame."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.storage import ROOT, provenance, repo_path

EXP = ROOT / 'result/reproduction'
CLEAN = ROOT / 'result/ucf101_clean'


def read_video(path, seed):
    meta = json.loads(path.with_suffix('.json').read_text())
    video = np.load(path, mmap_mode='r', allow_pickle=False)
    if (video.dtype != np.uint8 or video.ndim != 5 or video.shape[-1] != 3
            or min(video.shape) < 1 or list(video.shape) != meta['shape']
            or meta['seed'] != seed):
        raise ValueError(f'Invalid shape, dtype or seed for {path}')
    return video


def freeze(source, target, seed):
    sidecar = target.with_suffix('.json')
    if target.exists() or sidecar.exists():
        raise FileExistsError(target)
    x = read_video(source, seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(provenance(), config=dict(frame_index=0, repeats=x.shape[1]),
                inputs=[repo_path(source), repo_path(source.with_suffix('.json'))],
                seed=seed, model=None, shape=list(x.shape), clips=len(x), frames=x.shape[1],
                resolution=x.shape[2], layout='BTHWC', dtype='uint8')
    with target.open('xb') as stream:
        np.lib.format.write_array_header_1_0(stream, dict(
            descr=x.dtype.str, fortran_order=False, shape=x.shape))
        for clip in x:
            stream.write(clip[0].tobytes() * len(clip))
    with sidecar.open('x') as stream:
        json.dump(meta, stream, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    seed = parser.parse_args().seed
    freeze(CLEAN / f'data/clips_seed{seed}.npy', EXP / f'data/frozen_seed{seed}.npy', seed)
