"""Compute paired projectile FVD and between-seed sample standard deviations."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.features import fvd, load_features
from project.render import ALPHAS, N, OUT, SEEDS, conditions
from project.storage import provenance, repo_path

FIELDS = 'condition seed metric value reference_input evaluated_input input_type'.split()


def plot(path, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for ax, dataset in zip(axes, SEEDS):
        scores = {r['condition']: r for r in summary if r['dataset'] == dataset}
        keys = [k for k in ALPHAS if ALPHAS[k] <= 1]
        x = [ALPHAS[k] for k in keys]
        means = np.array([scores[k]['mean'] for k in keys])
        std = np.array([scores[k]['std'] for k in keys], dtype=float)
        ax.plot(x, means, 'o-', color='#17689c', label='Mean FVD')
        if np.isfinite(std).all():
            ax.fill_between(x, means-std, means+std, alpha=.18, color='#17689c', label='±1 SD')
        ax.axhline(scores['blur']['mean'], color='#b65114', ls='--', label='Blur')
        ax.set(title=dataset.capitalize(), xlabel='Acceleration error amplitude α',
               ylabel='FVD', xticks=x)
        ax.legend(fontsize=8)
    with path.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=range(3), help='Single common seed for diagnostics')
    parser.add_argument('--out', type=Path, default=OUT / 'stats')
    parser.add_argument('--all-alpha4', action='store_true',
                        help='Include alpha4 for every seed and default to stats/all_seeds')
    args = parser.parse_args()
    if args.all_alpha4 and args.out == OUT / 'stats':
        args.out = args.out / 'all_seeds'
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ('extension.csv', 'summary.csv', 'extension.png', 'summary.json'):
        if (args.out / name).exists():
            raise FileExistsError(args.out / name)
    rows, summary, inputs = [], [], []
    for dataset, count in SEEDS.items():
        scores = {}
        for seed in range(count) if args.seed is None else [args.seed]:
            for key in conditions(seed, all_alpha4=args.all_alpha4):
                path = OUT / 'latent' / f'i3d_{dataset}_{key}_seed{seed}.npy'
                feats, meta = load_features(path)
                if (feats.shape != (N, 400) or meta['seed'] != seed or meta['dataset'] != dataset
                        or meta['condition'] != key or meta['model'] != 'i3d_logits_400'):
                    raise ValueError(f'Inconsistent features at {path}')
                inputs.extend([repo_path(path), repo_path(path.with_suffix('.json'))])
                if key == 'R':
                    ref, reference = feats, repo_path(path)
                    continue
                if key == 'alpha0':
                    paired = meta['states']
                elif paired != meta['states']:
                    raise ValueError(f'Unpaired states at {path}')
                value = fvd(ref, feats)
                if not np.isfinite(value):
                    raise ValueError(f'Nonfinite FVD at {path}')
                scores.setdefault(key, []).append(value)
                rows.append([f'{dataset}_{key}', seed, 'FVD', value, reference, repo_path(path), 'latent'])
                if seed == 0 and key in ('alpha0', 'alpha4'):
                    print(dataset, 'B-1' if key == 'alpha0' else 'B-2', value, flush=True)
        for key, values in scores.items():
            summary.append(dict(dataset=dataset, condition=key, n=len(values),
                                mean=float(np.mean(values)),
                                std=float(np.std(values, ddof=1)) if len(values) > 1 else None))
    plot(args.out / 'extension.png', summary)
    with (args.out / 'extension.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    with (args.out / 'summary.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (args.out / 'summary.json').open('x') as stream:
        json.dump(dict(provenance(), inputs=inputs, seed=args.seed,
                       config=dict(seed_counts=SEEDS, ddof=1, alphas=ALPHAS, all_alpha4=args.all_alpha4),
                       summary=summary), stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
