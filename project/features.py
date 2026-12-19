"""Stateless I3D logits and population-covariance FVD."""

import json
from pathlib import Path
import warnings

import numpy as np
from scipy import linalg

I3D_DIM = 400
IMAGINARY_TOLERANCE = 1e-3
REQUIRED_META = {'model', 'resolution', 'frames', 'clips', 'seed', 'inputs'}


def load_i3d(device):
    """Load the upstream pretrained I3D in float32 evaluation mode."""
    import torch
    from cdfvd.third_party.i3d.utils import load_i3d_model

    return load_i3d_model(torch.device(device)).float().eval()


def extract_i3d(videos, model, batch_size=16):
    """Convert BTHWC uint8 clips to independent (B, 400) float32 logits."""
    import torch
    from cdfvd.third_party.i3d.utils import preprocess_i3d

    if not isinstance(videos, np.ndarray) or videos.dtype != np.uint8:
        raise TypeError('videos must be a uint8 numpy array')
    if videos.ndim != 5 or videos.shape[-1] != 3 or min(videos.shape[1:]) <= 0:
        raise ValueError('videos must have shape (B, T, H, W, 3)')
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    parameter = next(model.parameters())
    if parameter.dtype != torch.float32:
        raise ValueError('I3D must use float32 parameters')
    feats = np.empty((len(videos), I3D_DIM), dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(videos), batch_size):
                batch = videos[start:start + batch_size]
                inputs = preprocess_i3d(batch).to(device=parameter.device, dtype=torch.float32)
                logits = model(inputs)
                if tuple(logits.shape) != (len(batch), I3D_DIM):
                    raise ValueError(f'Expected I3D logits (B, {I3D_DIM}), got {tuple(logits.shape)}')
                feats[start:start + len(batch)] = logits.detach().cpu().float().numpy()
    finally:
        model.train(was_training)
    if not np.isfinite(feats).all():
        raise ValueError('I3D produced non-finite logits')
    return feats


def _features(feats):
    feats = np.asarray(feats)
    if feats.ndim != 2 or min(feats.shape) == 0:
        raise ValueError('features must be a nonempty (B, D) array')
    if not np.issubdtype(feats.dtype, np.floating):
        raise TypeError('features must have a real floating dtype')
    if not np.isfinite(feats).all():
        raise ValueError('features must be finite')
    return feats


def _paths(path):
    path = Path(path)
    if path.suffix != '.npy':
        path = Path(str(path) + '.npy')
    return path, path.with_suffix('.json')


def _metadata(meta, feats):
    if not isinstance(meta, dict) or REQUIRED_META - meta.keys():
        raise ValueError(f'meta must contain {sorted(REQUIRED_META)}')
    if meta['clips'] != len(feats):
        raise ValueError('metadata clips must match the feature count')
    return meta


def save_features(path, feats, meta):
    """Save floating features and required provenance as .npy and .json."""
    feats = _features(feats)
    payload = json.dumps(_metadata(meta, feats), indent=2, allow_nan=False) + '\n'
    array_path, meta_path = _paths(path)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_path, feats, allow_pickle=False)
    meta_path.write_text(payload, encoding='utf-8')


def load_features(path):
    """Return (features, metadata) from a .npy/.json pair."""
    array_path, meta_path = _paths(path)
    feats = _features(np.load(array_path, allow_pickle=False))
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    return feats, _metadata(meta, feats)


def mean_cov(feats):
    """Return float64 mean and covariance normalized by N (not N - 1)."""
    feats = _features(feats).astype(np.float64)
    n, d = feats.shape
    if n < d:
        warnings.warn(f'Only {n} features for dimension {d}; covariance is rank deficient.',
                      RuntimeWarning, stacklevel=2)
    mean = feats.mean(axis=0)
    # Match FeatureStats.get_mean_cov, including its normalization.
    covariance = feats.T @ feats / n - np.outer(mean, mean)
    return mean, covariance


def frechet_distance(mu1, s1, mu2, s2):
    """Compute upstream Eq. (1), retaining the real part without clipping."""
    values = [np.asarray(x) for x in (mu1, s1, mu2, s2)]
    if any(np.iscomplexobj(x) for x in values):
        raise ValueError('means and covariances must be real')
    mu1, s1, mu2, s2 = [x.astype(np.float64) for x in values]
    if mu1.ndim != 1 or mu1.size == 0 or mu2.shape != mu1.shape:
        raise ValueError('means must be nonempty vectors with matching dimensions')
    if s1.shape != (mu1.size, mu1.size) or s2.shape != s1.shape:
        raise ValueError('covariance dimensions must match the means')
    if not all(np.isfinite(x).all() for x in (mu1, s1, mu2, s2)):
        raise ValueError('means and covariances must be finite')
    root = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(root).all():
        raise ValueError('covariance square root is non-finite')
    if np.iscomplexobj(root):
        imaginary = float(np.max(np.abs(root.imag)))
        if imaginary > IMAGINARY_TOLERANCE:
            warnings.warn(f'sqrtm imaginary component {imaginary:.3g} exceeds '
                          f'{IMAGINARY_TOLERANCE}; using the real part.',
                          RuntimeWarning, stacklevel=2)
    return float(np.real(np.square(mu1 - mu2).sum() + np.trace(s1 + s2 - 2 * root)))


def fvd(feats_a, feats_b):
    """Compute FVD from two complete, independently extracted feature sets."""
    return frechet_distance(*mean_cov(feats_a), *mean_cov(feats_b))


def fvd_vs_stats(feats, pkl_path):
    """Compare features with a trusted upstream FeatureStats pickle."""
    from cdfvd.utils.metric_utils import FeatureStats

    stats = FeatureStats.load(str(pkl_path))
    if stats.num_items < stats.num_features:
        warnings.warn('Reference has fewer features than dimensions.', RuntimeWarning, stacklevel=2)
    return frechet_distance(*mean_cov(feats), *stats.get_mean_cov())
