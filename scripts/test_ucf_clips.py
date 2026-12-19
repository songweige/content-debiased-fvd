"""CPU checks for deterministic sampling, exclusions and cache artifacts."""

import argparse
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project.storage import provenance, repo_path
from project.ucf_clips import (DEFAULT_SEED, make_dataset, output_paths,
                               read_exclusions, select_indices, write_cache)


class FakeDataset:
    """Small deterministic clips with Python-random temporal offsets."""
    def __init__(self, root):
        self.paths = [str(root / f'class/video{i}.avi') for i in range(12)]
        self.clip_counts = [8] * 11 + [0]

    def __getitem__(self, idx):
        start = random.randint(0, self.clip_counts[idx] - 1)
        clip = np.empty((4, 32, 32, 3), dtype=np.uint8)
        for frame in range(4):
            clip[frame] = [idx * 20, (start + frame) * 20, 100]
        return clip, start


def expect_error(error_type, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f'Expected {error_type.__name__}')


def checks(seed):
    assert DEFAULT_SEED == 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset = FakeDataset(root)
        options = dict(n_clips=4, seq_len=4, resolution=32, seed=seed)
        initial_state = random.getstate()
        a = write_cache(dataset, root, root / 'a', **options)
        assert random.getstate() == initial_state
        again = write_cache(dataset, root, root / 'again.npy', **options)
        for key in ('paths', 'video_indices', 'clip_start_frames'):
            assert a[key] == again[key]
        first = np.load(root / 'a.npy', mmap_mode='r', allow_pickle=False)
        assert isinstance(first, np.memmap)
        assert first.shape == (4, 4, 32, 32, 3) and first.dtype == np.uint8
        np.testing.assert_array_equal(first, np.load(root / 'again.npy', allow_pickle=False))
        for row, (idx, start) in enumerate(zip(a['video_indices'], a['clip_start_frames'])):
            np.testing.assert_array_equal(first[row, 0, 0, 0], [idx * 20, start * 20, 100])
        assert len(set(a['paths'])) == a['clips'] and 11 not in a['video_indices']
        with Image.open(root / 'a.png') as image:
            assert image.size == (128, 4 * (32 + 24))
            image.verify()
        loaded = json.loads((root / 'a.json').read_text())
        assert loaded == a
        assert {'command', 'config', 'seed', 'git_commit', 'inputs'} <= loaded.keys()
        assert loaded['artifacts']['npy'] == repo_path(root / 'a.npy')
        b = write_cache(dataset, root, root / 'b', exclude=root / 'a.json', **options)
        assert b['exclude'] == repo_path(root / 'a.json')
        assert not set(a['paths']) & set(b['paths'])
        expect_error(FileExistsError, write_cache, dataset, root, root / 'a', **options)
        expect_error(ValueError, select_indices, a['paths'], [1] * 4, 5, seed)
        indices = select_indices(['b', 'a', 'c'], [1, 1, 1], 2, seed)
        reordered = select_indices(['c', 'b', 'a'], [1, 1, 1], 2, seed)
        assert [['b', 'a', 'c'][i] for i in indices] == [['c', 'b', 'a'][i] for i in reordered]
        bad = root / 'bad.json'
        bad.write_text(json.dumps({'clips': 1, 'paths': ['class/missing.avi']}))
        expect_error(ValueError, read_exclusions, bad, a['paths'])
        bad.write_text(json.dumps({'clips': 2, 'paths': [a['paths'][0]] * 2}))
        expect_error(ValueError, read_exclusions, bad, a['paths'])

        class BrokenDataset(FakeDataset):
            def __getitem__(self, idx):
                raise OSError('simulated decoder error')

        expect_error(RuntimeError, write_cache, BrokenDataset(root), root, root / 'broken', **options)
        assert not any(p.exists() for p in output_paths(root / 'broken').values())
        assert not list(root.glob('.ucf-clips-*'))
        assert random.getstate() == initial_state
    return ['seed default 0', 'same-seed paths/frames/bytes', 'uint8 memmap shape',
            'unique videos', 'disjoint exclusions', 'short-video filtering',
            'stable selection under path reorder', 'JSON/PNG validity',
            'invalid exclusions and insufficient population', 'overwrite refusal',
            'decoder failure cleanup', 'caller random state preserved']


def real_checks(data_folder, out, seed):
    """Optionally check the actual VideoDataset/PyAV path on a small dataset."""
    dataset = make_dataset(data_folder.resolve(), seq_len=16, resolution=128)
    options = dict(n_clips=4, seed=seed)
    a = write_cache(dataset, data_folder, out / 'real_a', **options)
    again = write_cache(dataset, data_folder, out / 'real_again', **options)
    b = write_cache(dataset, data_folder, out / 'real_b', seed=seed + 1,
                    n_clips=4, exclude=out / 'real_a.json')
    assert a['paths'] == again['paths']
    assert a['clip_start_frames'] == again['clip_start_frames']
    np.testing.assert_array_equal(np.load(out / 'real_a.npy', mmap_mode='r'),
                                  np.load(out / 'real_again.npy', mmap_mode='r'))
    assert not set(a['paths']) & set(b['paths'])
    return 'passed: same-seed byte equality and disjoint sets through VideoDataset'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--data_folder', type=Path, help='Optional real decoding test; at least 8 valid videos')
    parser.add_argument('--out', type=Path, default=ROOT / 'result/test_ucf_clips',
                        help='Experiment directory containing the output subfolders')
    args = parser.parse_args()
    (args.out / 'stats').mkdir(parents=True, exist_ok=True)
    report = dict(model=None, resolution=32, frames=4, clips=4, seed=args.seed,
                  inputs=['synthetic decoder'], real_decoding='not run')
    config = {key: repo_path(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    report.update(provenance(), config=config)
    try:
        report['checks'] = checks(args.seed)
        if args.data_folder:
            report['real_decoding'] = real_checks(args.data_folder, args.out / 'data', args.seed)
            report['real_settings'] = dict(resolution=128, frames=16, clips=4,
                                           inputs=[repo_path(args.data_folder)])
        report['status'] = 'passed'
        print('PASS:', ', '.join(report['checks']))
        print('Real decoding:', report['real_decoding'])
    except Exception as error:
        report.update(status='failed', error=type(error).__name__)
        raise
    finally:
        (args.out / 'stats/results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
