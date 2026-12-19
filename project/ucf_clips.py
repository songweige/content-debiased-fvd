"""Sample distinct videos through VideoDataset and cache one clip per video."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import random
import sys
import tempfile
import warnings

import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.storage import ROOT, provenance, repo_path

DEFAULT_CLIPS = 2048
DEFAULT_FRAMES = 16
DEFAULT_RESOLUTION = 128
DEFAULT_SEED = 0
DEFAULT_PREVIEW_CLIPS = 4
DEFAULT_PREVIEW_FRAMES = 4
LABEL_HEIGHT = 24
SCHEMA_VERSION = 1


def make_dataset(data_folder, seq_len, resolution):
    """Use upstream decoding/preprocessing, without fallback to another video."""
    from cdfvd.utils.data_utils import VideoDataset, preprocess, VID_EXTENSIONS

    class TrackedVideoDataset(VideoDataset):
        def get_random_clip_from_video(self, idx):
            count = len(self._clips.clips[idx])
            if count == 0:
                raise ValueError(f'Video {idx} has no valid clips')
            clip_id = random.randint(0, count - 1)
            # Upstream VideoClips uses step_between_clips=1, frame_rate=None.
            self.last_start = clip_id
            return idx, clip_id

        def __getitem__(self, idx):
            self.last_start = None
            video, _, _, actual_idx = self._clips.get_clip(int(idx))
            if actual_idx != idx or self.last_start is None:
                raise RuntimeError('VideoDataset returned a different video or untracked clip')
            result = preprocess(video, self.resolution, sample_every_n_frames=1)
            # Exactly the upstream float-to-byte conversion, with batch size one.
            x = result['video'].unsqueeze(0)
            clip = (x * 255).permute(0, 2, 3, 4, 1).byte().numpy()[0]
            return clip, self.last_start

    with warnings.catch_warnings():
        dataset = TrackedVideoDataset(str(data_folder), sequence_length=seq_len,
                                      resolution=resolution, sample_every_n_frames=1)
    dataset.paths = [str(Path(p).resolve()) for p in dataset._clips.video_paths]
    dataset.clip_counts = [len(clips) for clips in dataset._clips.clips]
    discovered = {str(p.resolve()) for p in Path(data_folder).rglob('*')
                  if p.is_file() and p.suffix in VID_EXTENSIONS}
    if set(dataset.paths) != discovered:
        raise ValueError('VideoClips metadata is stale; rebuild metadata_<frames>.pkl in the data folder')
    return dataset


def relative_paths(paths, data_folder):
    """Return portable identities while retaining upstream video indices."""
    root = Path(data_folder).resolve()
    result = [Path(p).resolve().relative_to(root).as_posix() for p in paths]
    if len(set(result)) != len(result):
        raise ValueError('Dataset contains duplicate video paths')
    return result


def read_exclusions(path, available_paths):
    """Read dataset-relative paths from another completed clip manifest."""
    if path is None:
        return set()
    meta = json.loads(Path(path).read_text(encoding='utf-8'))
    paths = meta.get('paths')
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
        raise ValueError('Exclude JSON must contain a nonempty paths list')
    if any(PurePosixPath(p).is_absolute() or '..' in PurePosixPath(p).parts for p in paths):
        raise ValueError('Excluded paths must be relative to data_folder')
    excluded = set(paths)
    if len(excluded) != len(paths) or meta.get('clips') != len(paths):
        raise ValueError('Exclude JSON has duplicate paths or an inconsistent clips count')
    unknown = excluded - set(available_paths)
    if unknown:
        raise ValueError(f'Excluded paths not in this dataset: {sorted(unknown)[:3]}')
    return excluded


def select_indices(paths, clip_counts, n_clips, seed, excluded=()):
    """Sample eligible videos without replacement in stable path order."""
    if n_clips <= 0 or len(paths) != len(clip_counts):
        raise ValueError('Invalid clip count or dataset metadata')
    excluded = set(excluded)
    eligible = sorted((i for i, p in enumerate(paths)
                       if clip_counts[i] > 0 and p not in excluded), key=lambda i: paths[i])
    if n_clips > len(eligible):
        raise ValueError(f'Requested {n_clips} videos but only {len(eligible)} are eligible after exclusion')
    return np.random.default_rng(seed).choice(eligible, size=n_clips, replace=False).tolist()


def save_grid(path, clips, n_clips, n_frames):
    """Save rows of clips and columns of uniformly spaced frames."""
    rows = min(n_clips, len(clips))
    times = np.unique(np.linspace(0, clips.shape[1] - 1,
                                  min(n_frames, clips.shape[1]), dtype=int))
    height, width = clips.shape[2:4]
    grid = Image.new('RGB', (len(times) * width, rows * (height + LABEL_HEIGHT)), 'white')
    draw = ImageDraw.Draw(grid)
    for row in range(rows):
        top = row * (height + LABEL_HEIGHT)
        for col, frame in enumerate(times):
            draw.text((col * width + 2, top + 4), f'clip {row}, t={frame}', fill='black')
            grid.paste(Image.fromarray(clips[row, frame]), (col * width, top + LABEL_HEIGHT))
    grid.save(path)
    return {'clip_rows': list(range(rows)), 'frame_offsets': times.tolist()}


def output_paths(out):
    out = Path(out)
    if out.suffix == '.npy':
        out = out.with_suffix('')
    return {kind: Path(str(out) + '.' + kind) for kind in ('npy', 'json', 'png')}


def write_cache(dataset, data_folder, out, *, n_clips=DEFAULT_CLIPS,
                seq_len=DEFAULT_FRAMES, resolution=DEFAULT_RESOLUTION,
                seed=DEFAULT_SEED, exclude=None, preview_clips=DEFAULT_PREVIEW_CLIPS,
                preview_frames=DEFAULT_PREVIEW_FRAMES):
    """Write a bounded-memory clip cache and publish the manifest last."""
    if min(n_clips, seq_len, resolution, preview_clips, preview_frames) <= 0 or seed < 0:
        raise ValueError('Counts must be positive and seed nonnegative')
    destinations = output_paths(out)
    if any(p.exists() for p in destinations.values()):
        raise FileExistsError(f'Output already exists for {out}; choose another --out')
    paths = relative_paths(dataset.paths, data_folder)
    excluded = read_exclusions(exclude, paths)
    indices = select_indices(paths, dataset.clip_counts, n_clips, seed, excluded)
    shape = (n_clips, seq_len, resolution, resolution, 3)
    meta = dict(schema_version=SCHEMA_VERSION, model=None, resolution=resolution,
                frames=seq_len, clips=n_clips, seed=seed, inputs=[repo_path(data_folder)],
                dataset_root=repo_path(data_folder), shape=list(shape), dtype='uint8',
                layout='BTHWC', sample_every_n_frames=1, video_indices=indices,
                paths=[paths[i] for i in indices], clip_start_frames=[],
                index_basis='VideoDataset._clips.video_paths',
                start_frame_basis='zero-based decoded frame; step_between_clips=1, frame_rate=None',
                sampling='numpy.default_rng, sorted relative paths, without replacement',
                clip_rng='Python random.Random, seeded before sequential decoding',
                exclude=None if exclude is None else repo_path(exclude),
                excluded_paths=sorted(excluded),
                skipped_short_paths=[p for p, count in zip(paths, dataset.clip_counts) if count == 0],
                artifacts={k: repo_path(p) for k, p in destinations.items()})
    if exclude is not None:
        meta['inputs'].append(meta['exclude'])
    meta.update(provenance(), config=dict(
        data_folder=meta['dataset_root'], out=repo_path(out), seed=seed,
        n_clips=n_clips, seq_len=seq_len, resolution=resolution,
        exclude=meta['exclude'], preview_clips=preview_clips,
        preview_frames=preview_frames, sample_every_n_frames=1))
    destinations['npy'].parent.mkdir(parents=True, exist_ok=True)
    previous_random_state = random.getstate()
    published = []
    try:
        random.seed(seed)
        with tempfile.TemporaryDirectory(prefix='.ucf-clips-', dir=destinations['npy'].parent) as tmp:
            temp = {k: Path(tmp) / p.name for k, p in destinations.items()}
            cache = np.lib.format.open_memmap(temp['npy'], mode='w+', dtype=np.uint8, shape=shape)
            try:
                for row, idx in enumerate(indices):
                    try:
                        clip, start = dataset[idx]
                    except Exception as error:
                        raise RuntimeError(f'Failed video {idx}: {paths[idx]}') from error
                    if clip.shape != shape[1:] or clip.dtype != np.uint8:
                        raise ValueError(f'Invalid clip for {paths[idx]}: {clip.shape}, {clip.dtype}')
                    if not isinstance(start, (int, np.integer)) or not 0 <= start < dataset.clip_counts[idx]:
                        raise ValueError(f'Invalid start frame for {paths[idx]}: {start}')
                    cache[row] = clip
                    meta['clip_start_frames'].append(int(start))
                cache.flush()
                meta['preview'] = save_grid(temp['png'], cache, preview_clips, preview_frames)
            finally:
                del cache
            temp['json'].write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            # Exclusive links prevent overwriting another process's outputs.
            for kind in ('npy', 'png', 'json'):
                os.link(temp[kind], destinations[kind])
                published.append(destinations[kind])
    except BaseException:
        for path in published:
            path.unlink()
        raise
    finally:
        random.setstate(previous_random_state)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_folder', type=Path, default=Path('data_download/UCF-101'))
    parser.add_argument('--n_clips', type=int, default=DEFAULT_CLIPS)
    parser.add_argument('--seq_len', type=int, default=DEFAULT_FRAMES)
    parser.add_argument('--resolution', type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--out', type=Path, help='File basename, optionally ending in .npy')
    parser.add_argument('--exclude', type=Path)
    parser.add_argument('--preview_clips', type=int, default=DEFAULT_PREVIEW_CLIPS)
    parser.add_argument('--preview_frames', type=int, default=DEFAULT_PREVIEW_FRAMES)
    args = parser.parse_args()
    if min(args.n_clips, args.seq_len, args.resolution, args.preview_clips, args.preview_frames) <= 0 or args.seed < 0:
        parser.error('Counts must be positive and seed nonnegative')
    if not args.data_folder.is_dir():
        parser.error(f'Dataset folder does not exist: {args.data_folder}')
    out = args.out or ROOT / f'result/ucf101_clean/data/clips_seed{args.seed}'
    if any(path.exists() for path in output_paths(out).values()):
        parser.error(f'Output already exists for {out}; choose another --out')
    print('Loading VideoDataset metadata...', flush=True)
    dataset = make_dataset(args.data_folder.resolve(), args.seq_len, args.resolution)
    meta = write_cache(dataset, args.data_folder, out, n_clips=args.n_clips,
                       seq_len=args.seq_len, resolution=args.resolution, seed=args.seed,
                       exclude=args.exclude, preview_clips=args.preview_clips,
                       preview_frames=args.preview_frames)
    print(f'Saved {meta["clips"]} distinct clips: {output_paths(out)["json"]}', flush=True)


if __name__ == '__main__':
    main()
