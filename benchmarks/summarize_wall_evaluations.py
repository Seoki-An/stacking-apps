"""Summarize completed Fig. 5 pairs at equal cumulative physics counts.

python benchmarks/summarize_wall_evaluations.py RESULTS > counts.csv
Add --plot coverage.png to plot both elapsed time and evaluation counts.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

BUDGETS = (5000, 10000, 15000, 20000)
METHODS = ('mcts', 'wide_greedy')


def completed_pairs(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    for seed in manifest['seed_order']:
        paths = [directory / f'{method}-seed{seed}.json' for method in METHODS]
        if all(path.exists() for path in paths):
            reports = [json.loads(path.read_text()) for path in paths]
            if all(report['complete'] for report in reports):
                yield seed, [trajectory(report) for report in reports]


def trajectory(report):
    """Each decision charges its full batch before a new placement is committed."""
    points = [(0.0, 0, 0.0)]
    count = 0
    for step in report['steps']:
        count += step['total_evaluations']
        coverage = points[-1][2] if step['selected_id'] is None else step['coverage_percent']
        points.append((step['episode_elapsed_s'] / 60, count, coverage))
    return points


def plot_pairs(pairs, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, len(pairs), sharey=True, squeeze=False,
                                layout='constrained', figsize=(3 * len(pairs) + 1, 5.5))
    for column, (seed, curves) in enumerate(pairs):
        for method, curve, color in zip(METHODS, curves, ('#16697a', '#aa4d1f'), strict=True):
            minutes, counts, coverage = zip(*curve)
            for axis, x, limit, label in zip(
                axes[:, column], (minutes, counts), (60, BUDGETS[-1]),
                ('Elapsed time (min)', 'Physics evaluations'), strict=True
            ):
                axis.step(x, coverage, where='post', color=color, label=method)
                if x[-1] < limit:
                    axis.plot([x[-1], limit], [coverage[-1]] * 2, ':', color=color)
                axis.set(xlim=(0, limit), xlabel=label)
                axis.grid(axis='y', alpha=.25)
        axes[0, column].set_title(f'Seed {seed}')
    for axis in axes[:, 0]:
        axis.set_ylabel('Target coverage (%)')
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=2)
    figure.savefig(destination, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    pairs = list(completed_pairs(args.directory))
    if not pairs:
        parser.error('No complete seed pairs in this directory')
    writer = csv.writer(sys.stdout)
    writer.writerow(('seed', 'evaluation_budget', *METHODS, 'mcts_minus_greedy_pp'))
    for seed, curves in pairs:
        for budget in BUDGETS:
            a, b = (next(cov for _, count, cov in reversed(curve) if count <= budget)
                    for curve in curves)
            writer.writerow((seed, budget, a, b, a - b))
    if args.plot:
        plot_pairs(pairs, args.plot)


if __name__ == '__main__':
    main()
