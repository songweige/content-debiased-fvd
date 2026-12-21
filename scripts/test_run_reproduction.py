"""CPU checks, including a Clean-FID comparison with temporary PNG folders."""

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.make_frozen import freeze
from project.frame_fid import batches
from scripts import run_reproduction as run


def checks(root, seed):
    data = root / 'data'
    data.mkdir()
    x = np.random.default_rng(seed).integers(0, 256, (3, 16, 32, 32, 3), dtype=np.uint8)
    src, dst = data / 'clean.npy', data / 'frozen.npy'
    np.save(src, x)
    src.with_suffix('.json').write_text(json.dumps(dict(shape=x.shape, seed=seed)))
    freeze(src, dst, seed)
    np.testing.assert_array_equal(np.load(dst), np.repeat(x[:, :1], 16, axis=1))
    with np.testing.assert_raises(FileExistsError):
        freeze(src, dst, seed)
    scores = {f'{m}_sev{k}': k * scale for m, scale in [('S', 4), ('ST', 5)] for k in range(1, 6)}
    scores['frozen'] = 99
    row = run.summary('FVD', scores, 3)
    assert (row['S'], row['ST'], row['change_pct'], row['frozen_over_A2']) == (12, 15, 25, 33)
    del scores['S_sev1']
    assert run.summary('FID', scores, 3)['change_pct'] is None
    out = root / 'stats'
    out.mkdir()
    rows = [run.measurement('frozen', seed, m, 1, src, dst) for m in ('FID', 'FVD')]
    run.write_csv(out / 'reproduction.csv', run.FIELDS, rows)
    with (out / 'reproduction.csv').open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == 'condition seed metric value reference_input evaluated_input input_type'.split()
        assert [(r['metric'], r['input_type']) for r in reader] == [('FID', 'data'), ('FVD', 'latent')]
    with np.testing.assert_raises(FileExistsError):
        run.check_outputs(out)
    run.plot(out / 'test.png', dict(FVD=scores, FID=scores), 3)
    print('PASS frozen, aggregation, CSV, plot and overwrite checks')


def png_check(root, seed):
    import torch
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor

    device = torch.device('cpu')
    model = build_feature_extractor('clean', device=device, use_dataparallel=False)
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, (200, 64, 64, 3), dtype=np.uint8)
    feats = []
    for name, frames in [('a', images), ('b', images // 2)]:
        folder = root / name
        folder.mkdir()
        for i, image in enumerate(frames):
            Image.fromarray(image).save(folder / f'{i:04d}.png')
        feats.append(np.concatenate(list(batches(frames, model, device, 16))))
    expected = fid.compute_fid(str(root / 'a'), str(root / 'b'), mode='clean', device=device,
                               batch_size=16, num_workers=0, use_dataparallel=False)
    actual = fid.fid_from_feats(*feats)
    same = fid.fid_from_feats(feats[0], feats[0])
    print('PNG, array, self FID', expected, actual, same)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(same, 0, atol=1e-3)
    print('PASS Clean-FID')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--skip-fid', action='store_true', help='Only run checks without model weights')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        checks(Path(tmp), args.seed)
        if not args.skip_fid:
            png_check(Path(tmp), args.seed)
