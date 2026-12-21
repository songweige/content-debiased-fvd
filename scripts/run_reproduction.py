"""Measure paired motion blur and frozen clips against clean UCF-101."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.features import load_features, fvd
from project.frame_fid import FrameFeatures
from project.make_frozen import CLEAN, EXP
from project.storage import ROOT, provenance, repo_path

FIELDS = 'condition seed metric value reference_input evaluated_input input_type'.split()
PAPER = {'FID': (133.15, 133.69, 0.4), 'FVD': (1460.18, 1705.27, 16.8)}
LEVELS = range(1, 6)
CONDITIONS = [f'{m}_sev{k}' for m in ('S', 'ST') for k in LEVELS] + ['frozen']
OUTPUTS = ('reproduction.csv', 'summary.csv', 'summary.json', 'reproduction.png')


def measurement(name, seed, metric, value, ref, path):
    return dict(condition=name, seed=seed, metric=metric, value=value,
                reference_input=repo_path(ref), evaluated_input=repo_path(path),
                input_type='data' if metric == 'FID' else 'latent')


def summary(metric, values, baseline):
    s, st, change = PAPER[metric]
    row = dict(metric=metric, paper_S=s, paper_ST=st, paper_change_pct=change)
    for mode in ('S', 'ST'):
        scores = [values.get(f'{mode}_sev{k}') for k in LEVELS]
        row[mode] = sum(scores) / 5 if None not in scores else None
    row['change_fraction'] = ((row['ST'] - row['S']) / row['S']
                              if row['S'] and row['ST'] is not None else None)
    row['change_pct'] = None if row['change_fraction'] is None else 100 * row['change_fraction']
    row['frozen'] = values.get('frozen')
    row['A2'] = baseline if metric == 'FVD' else None
    for name in ('S', 'ST', 'frozen'):
        row[name + '_over_A2'] = row[name] / baseline if row['A2'] and row[name] is not None else None
    return row


def check_outputs(directory):
    for name in OUTPUTS:
        if (directory / name).exists():
            raise FileExistsError(f'{directory / name} exists. Choose a fresh --out directory.')


def write_csv(path, fields, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(path, values, baseline):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric in zip(axes, ('FVD', 'FID')):
        for mode, marker in [('S', 'o'), ('ST', 's')]:
            ax.plot(LEVELS, [values[metric].get(f'{mode}_sev{k}', math.nan) for k in LEVELS],
                    marker=marker, label=mode)
        if metric == 'FVD':
            ax.axhline(baseline, color='gray', linestyle='--', label='A-2')
        ax.set(xlabel='Severity', ylabel=metric, xticks=list(LEVELS))
        ax.legend()
    with path.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, default=EXP / 'stats', help='Fresh stats directory')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch_size must be positive')
    check_outputs(args.out)
    check = ROOT / 'result/checkA/stats/checkA.csv'
    baseline = 73.98
    inputs = set()
    if check.exists():
        with check.open() as stream:
            matches = [float(r['value']) for r in csv.DictReader(stream)
                       if r['condition'] == 'A2_same_distribution' and r['metric'] == 'FVD'
                       and r['seed'] == '0']
        if len(matches) != 1 or not math.isfinite(matches[0]) or matches[0] <= 0:
            raise ValueError('Expected one positive A-2 score')
        baseline = matches[0]
        inputs.add(repo_path(check))
    else:
        warnings.warn('Check A CSV missing. Using supplied A-2 value 73.98')
    rows, skipped = [], []
    values = {'FVD': {}, 'FID': {}}
    cache = FrameFeatures(args.device, args.batch_size)
    seed = args.seed

    def features(path, name, metric):
        inputs.update([repo_path(path), repo_path(path.with_suffix('.json'))])
        if metric == 'FID':
            target = EXP / f'latent/inception_{name}_seed{seed}.npy'
            result = cache.get(path, target, seed)
            inputs.update([repo_path(target), repo_path(target.with_suffix('.json'))])
            return result
        x, meta = load_features(path)
        if x.shape != (2048, 400) or meta['seed'] != seed or meta['model'] != 'i3d_logits_400':
            raise ValueError(f'Unexpected I3D features at {path}')
        return x

    for metric in values:
        video = metric == 'FID'
        ref = CLEAN / (f'data/clips_seed{seed}.npy' if video else f'latent/i3d_clean_seed{seed}.npy')
        reference = None
        for name in CONDITIONS:
            path = EXP / (f'data/{name}_seed{seed}.npy' if video else f'latent/i3d_{name}_seed{seed}.npy')
            missing = [repo_path(p) for x in (ref, path) for p in (x, x.with_suffix('.json')) if not p.is_file()]
            if missing:
                skipped.append(dict(condition=name, metric=metric, missing=missing))
                warnings.warn(f'Skipping {metric} {name}, missing {missing}')
                continue
            if reference is None:
                reference = features(ref, 'clean', metric)
            x = features(path, name, metric)
            if video:
                from cleanfid import fid
                value = float(fid.fid_from_feats(reference, x))
            else:
                value = fvd(reference, x)
            if not math.isfinite(value):
                raise ValueError(f'Nonfinite {metric} for {name}')
            print(metric, name, value, flush=True)
            values[metric][name] = value
            rows.append(measurement(name, seed, metric, value, ref, path))
    if not rows:
        raise FileNotFoundError('No complete comparisons')
    table = [summary(m, values[m], baseline) for m in PAPER]
    report = dict(provenance(), seed=seed, inputs=sorted(inputs), skipped=skipped, summary=table,
                  config=dict(device=args.device, batch_size=args.batch_size, fid_mode='clean',
                              frames='all 16', clips=2048, A2=baseline, out=repo_path(args.out)))
    args.out.mkdir(parents=True, exist_ok=True)
    plot(args.out / OUTPUTS[3], values, baseline)
    write_csv(args.out / OUTPUTS[0], FIELDS, rows)
    write_csv(args.out / OUTPUTS[1], list(table[0]), table)
    with (args.out / OUTPUTS[2]).open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print('Metric        S       ST   Change %    Frozen')
    for row in table:
        print(row['metric'], *[f'{row[k]:9.2f}' if row[k] is not None else '      N/A'
                              for k in ('S', 'ST', 'change_pct', 'frozen')])


if __name__ == '__main__':
    main()
