"""Run CPU checks or the T1--T4 I3D acceptance suite; every run writes JSON."""

import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project.storage import provenance, repo_path
from project.features import (fvd, fvd_vs_stats, frechet_distance, load_features,
                              load_i3d, extract_i3d, mean_cov, save_features)

RANDOM_CLIPS = 64
EXAMPLE_CLIPS = 16
FRAMES = 16
RESOLUTION = 128
REFERENCE_FVD = 3460.69
REFERENCE_STATS = 'i3d_ucf101_2048_res128_len16_skip1_seed0.pkl'


def relative_diff(a, b):
    return abs(a - b) / max(abs(a), abs(b), np.finfo(np.float64).eps)


def cpu_checks(seed):
    """Check analytic distances, population covariance and serialization."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(64, 8)).astype(np.float32)
    mu, cov = mean_cov(a)
    assert mu.dtype == cov.dtype == np.float64
    np.testing.assert_allclose(cov, np.cov(a, rowvar=False, bias=True), atol=1e-12)
    assert abs(fvd(a, a)) < 1e-10
    np.testing.assert_allclose(fvd(a, a + 2), 4 * a.shape[1], rtol=1e-6)
    np.testing.assert_allclose(frechet_distance(np.zeros(2), np.diag([1., 4.]),
                                               np.ones(2), np.diag([9., 16.])), 10.)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        mean_cov(a[:2])
        assert any('rank deficient' in str(w.message) for w in caught)
    # Singular, one-sample covariance is valid and has normalization 1/N.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        np.testing.assert_array_equal(mean_cov(a[:1])[1], np.zeros((8, 8)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        frechet_distance(np.zeros(2), np.eye(2), np.zeros(2), -np.eye(2))
        assert any('imaginary component' in str(w.message) for w in caught)
    for invalid in (np.empty((0, 8)), np.ones(8), np.full((2, 8), np.nan)):
        try:
            mean_cov(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid features accepted')
    meta = dict(model='synthetic', resolution=None, frames=None, clips=len(a),
                seed=seed, inputs=[], config=dict(generator='numpy.default_rng.normal',
                                                    shape=list(a.shape)), **provenance())
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'features'
        save_features(path, a, meta)
        restored, restored_meta = load_features(path.with_suffix('.npy'))
        np.testing.assert_array_equal(restored, a)
        assert restored_meta == meta
        try:
            save_features(path, a, dict(meta, clips=1))
        except ValueError:
            pass
        else:
            raise AssertionError('incorrect clip count accepted')
    return {'status': 'passed', 'checks': 'covariance, analytic FVD, singular covariance, '
            'warnings, invalid inputs, feature/metadata round trip'}


def seed_torch(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def record(report, name, value, error, tolerance):
    passed = bool(np.isfinite(error) and error < tolerance)
    report['tests'][name] = dict(value=float(value), error=float(error),
                                tolerance=tolerance, passed=passed)
    print(f'{name}: {value:.10g}; error={error:.3g}; {"PASS" if passed else "FAIL"}', flush=True)


def gpu_checks(args, report):
    import torch
    from einops import rearrange
    from torch.utils.data import DataLoader
    from cdfvd.utils.data_utils import VideoDataset

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --cpu-only for numerical checks')
    if not args.stats.is_file():
        raise FileNotFoundError(f'Missing reference stats: {args.stats}; see project/README.md')
    seed_torch(args.seed)
    model = load_i3d(args.device)
    rng = np.random.default_rng(args.seed)
    shape = (RANDOM_CLIPS, FRAMES, RESOLUTION, RESOLUTION, 3)
    a = rng.integers(0, 256, shape, dtype=np.uint8)
    b = rng.integers(0, 256, shape, dtype=np.uint8)
    fa = extract_i3d(a, model, args.batch_size)
    fb = extract_i3d(b, model, args.batch_size)
    feature_meta = dict(model='i3d_logits_400', resolution=RESOLUTION, frames=FRAMES,
                        clips=RANDOM_CLIPS, seed=args.seed)
    feature_meta.update(command=report['command'], git_commit=report['git_commit'],
                        config=dict(report['config'], frames=FRAMES, resolution=RESOLUTION,
                                    random_clips=RANDOM_CLIPS, example_clips=EXAMPLE_CLIPS,
                                    loader_batch_size=EXAMPLE_CLIPS, shuffle=True))
    for name, features in [('random_a', fa), ('random_b', fb)]:
        save_features(args.out / 'latent' / name, features,
                      dict(feature_meta, inputs=[], sample_set=name, rng='numpy.default_rng',
                           batch_size=args.batch_size))
    # Exercise the persisted features used by downstream experiments.
    fa, _ = load_features(args.out / 'latent/random_a')
    fb, _ = load_features(args.out / 'latent/random_b')
    aa = fvd(fa, fa)
    ab, ba = fvd(fa, fb), fvd(fb, fa)
    record(report, 'T1', aa, abs(aa), 1e-3)
    record(report, 'T2', ab, relative_diff(ab, ba), 1e-6)
    report['tests']['T2']['reverse'] = ba
    # Release the first model before creating a fresh reference evaluator.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    from cdfvd.fvd import cdfvd
    reference = cdfvd('i3d', n_real='full', n_fake='full',
                      seed=args.seed, device=args.device)
    expected = float(reference.compute_fvd(a, b))
    record(report, 'T3', ab, relative_diff(ab, expected), 1e-4)
    report['tests']['T3']['reference'] = expected
    del a, b
    model = reference.model
    del reference
    # Match smoke_test_ucf: default seed=42, shuffle=True, workers=4, batch=16.
    # VideoDataset suppresses warnings globally; contain that upstream side effect.
    with warnings.catch_warnings():
        dataset = VideoDataset(str(args.examples), sequence_length=FRAMES,
                               resolution=RESOLUTION, sample_every_n_frames=1)
    if len(dataset) != EXAMPLE_CLIPS:
        raise ValueError(f'T4 requires exactly {EXAMPLE_CLIPS} videos; found {len(dataset)}')
    if any(len(clips) == 0 for clips in dataset._clips.clips):
        raise ValueError('An example video has no valid clip')
    loader = DataLoader(dataset, batch_size=EXAMPLE_CLIPS, num_workers=args.workers,
                        shuffle=True, pin_memory=True)
    seed_torch(args.seed)
    example_features = []
    for batch in loader:
        videos = rearrange(batch['video'] * 255, 'b c t h w -> b t h w c').byte().numpy()
        example_features.append(extract_i3d(videos, model, args.batch_size))
    example_features = np.concatenate(example_features)
    assert len(example_features) == EXAMPLE_CLIPS
    paths = [Path(path).resolve().relative_to(args.examples.resolve()).as_posix()
             for path in dataset._clips.video_paths]
    report['inputs']['example_paths'] = paths
    save_features(args.out / 'latent/example16', example_features,
                  dict(feature_meta, clips=EXAMPLE_CLIPS, inputs=[repo_path(args.examples)],
                       dataset_root=repo_path(args.examples), dataset_paths=paths,
                       workers=args.workers, shuffle=True, loader_batch_size=EXAMPLE_CLIPS,
                       batch_size=args.batch_size, stats=repo_path(args.stats)))
    value = fvd_vs_stats(example_features, args.stats)
    record(report, 'T4', value, relative_diff(value, REFERENCE_FVD), 1e-3)
    report['tests']['T4']['reference'] = REFERENCE_FVD
    report['inputs']['latents'] = {
        name: repo_path(args.out / 'latent' / (name + '.npy'))
        for name in ('random_a', 'random_b', 'example16')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42,
                        help='42 reproduces the original UCF smoke-test RNG setup')
    parser.add_argument('--cpu-only', action='store_true', help='NumPy/SciPy checks; no model downloads')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--examples', type=Path, default=ROOT / 'example_videos')
    parser.add_argument('--stats', type=Path, default=ROOT / 'cdfvd/fvd_stats_cache' / REFERENCE_STATS)
    parser.add_argument('--out', type=Path, default=ROOT / 'result/test_features',
                        help='Experiment directory containing the output subfolders')
    args = parser.parse_args()
    if args.batch_size <= 0 or args.workers < 0:
        parser.error('batch-size must be positive and workers nonnegative')
    (args.out / 'stats').mkdir(parents=True, exist_ok=True)
    report = dict(model='synthetic' if args.cpu_only else 'i3d_logits_400',
                  resolution=None if args.cpu_only else RESOLUTION,
                  frames=None if args.cpu_only else FRAMES,
                  clips={'random': RANDOM_CLIPS, 'examples': EXAMPLE_CLIPS}, seed=args.seed,
                  inputs={'examples': repo_path(args.examples), 'stats': repo_path(args.stats)},
                  mode='cpu-only' if args.cpu_only else 'T1-T4', tests={},
                  batch_size=args.batch_size, workers=args.workers, device=args.device)
    status = 1
    config = {key: repo_path(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    report.update(provenance(), config=config)
    try:
        report['cpu_checks'] = cpu_checks(args.seed)
        if not args.cpu_only:
            gpu_checks(args, report)
        status = int(not all(t['passed'] for t in report['tests'].values()))
        report['status'] = 'passed' if status == 0 else 'failed'
    except Exception as error:
        report['status'] = 'error'
        report['error'] = type(error).__name__
        raise
    finally:
        path = args.out / 'stats/results.json'
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'Report: {path}', flush=True)
    return status


if __name__ == '__main__':
    sys.exit(main())
