"""Compare clean UCF features with public statistics, each other and severity-5 blur."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.features import I3D_DIM, fvd, fvd_vs_stats, load_features
from project.storage import ROOT, provenance, repo_path

CLEAN = ROOT / 'result/ucf101_clean/latent'
BLUR = ROOT / 'result/exp1_content_bias/latent'
PUBLIC = ROOT / 'cdfvd/fvd_stats_cache/i3d_ucf101_2048_res128_len16_skip1_seed0.pkl'
FIELDS = 'condition seed metric value reference_input evaluated_input input_type'.split()
EXPECTED = 2048


def public_count(path):
    from cdfvd.utils.metric_utils import FeatureStats
    return FeatureStats.load(str(path)).num_items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean0', type=Path, default=CLEAN / 'i3d_clean_seed0.npy')
    parser.add_argument('--clean1', type=Path, default=CLEAN / 'i3d_clean_seed1.npy')
    parser.add_argument('--public', type=Path, default=PUBLIC)
    parser.add_argument('--s', type=Path, default=BLUR / 'i3d_S_sev5_seed0.npy')
    parser.add_argument('--st', type=Path, default=BLUR / 'i3d_ST_sev5_seed0.npy')
    parser.add_argument('--out', type=Path, default=ROOT / 'result/checkA/stats',
                        help='Directory for checkA.csv and checkA.json')
    parser.add_argument('--seed', type=int, default=0, help='Expected reference clean seed')
    args = parser.parse_args(argv)
    paths = {k: v for k, v in vars(args).items() if isinstance(v, Path)}
    config = {k: repo_path(v) for k, v in paths.items()}
    report = dict(provenance(), config=dict(config, seed=args.seed, expected_clips=EXPECTED),
                  seed=args.seed, inputs=[config['public']], skipped=[])
    counts = {'public': public_count(args.public)}
    arrays, seeds = {}, {}
    for key in ('clean0', 'clean1', 's', 'st'):
        path = paths[key]
        if key in ('s', 'st') and not path.exists():
            condition = f'A3_detect_{key.upper()}_sev5'
            print(f'Skipping {condition}, missing {config[key]}')
            report['skipped'].append(condition)
            continue
        features, meta = load_features(path)
        if meta['model'] != 'i3d_logits_400' or features.shape[1] != I3D_DIM:
            raise ValueError(f'Expected I3D logits in {path}')
        if key != 'clean1' and meta['seed'] != args.seed:
            raise ValueError(f'Unexpected reference or blur seed in {path}')
        arrays[key], seeds[key], counts[key] = features, meta['seed'], len(features)
        report['inputs'].extend([config[key], repo_path(path.with_suffix('.json'))])
    report['counts'] = counts
    if set(counts.values()) != {EXPECTED}:
        warnings.warn(f'Check sample sizes, expected {EXPECTED} each, found {counts}')
    rows = []

    def add(condition, seed, ref, target, value):
        if not math.isfinite(value):
            raise ValueError(f'Non-finite FVD for {condition}')
        rows.append([condition, seed, 'FVD', value, config[ref], config[target], 'latent'])

    for key in ('clean0', 'clean1'):
        add('A1_public_stats', seeds[key], 'public', key, fvd_vs_stats(arrays[key], args.public))
    baseline = fvd(arrays['clean0'], arrays['clean1'])
    add('A2_same_distribution', args.seed, 'clean0', 'clean1', baseline)
    for key in ('s', 'st'):
        if key in arrays:
            add(f'A3_detect_{key.upper()}_sev5', args.seed, 'clean0', key,
                fvd(arrays['clean0'], arrays[key]))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'checkA.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    (args.out / 'checkA.json').write_text(json.dumps(report, indent=2) + '\n')
    for condition, seed, _, value, *_ in rows:
        ratio = f'{value / baseline:.3f}x A-2' if baseline > 0 else 'ratio unavailable'
        print(f'{condition} seed={seed} FVD={value:.6g} ({ratio})')


if __name__ == '__main__':
    main()
