"""Predeclared E21 supplementary comparisons, diagnostics and exportable plots."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(xs):
    mean, sd = statistics.mean(xs), statistics.stdev(xs)
    half = 4.302652729911275*sd/math.sqrt(3)
    return dict(mean=mean, sd=sd, ci95_low=mean-half, ci95_high=mean+half)


def main(root):
    assert json.loads((root/'audit.json').read_text())['passed']
    per_seed, agg = read(root/'per_seed.csv'), read(root/'aggregate.csv')
    conditions = ['E21a', 'E21b', 'E21c', 'E21d', 'E21e']
    comparisons = []
    for condition in conditions[1:]:
        for stage in ('all', 'early', 'middle', 'late'):
            diffs = []
            for seed in range(3):
                def value(c):
                    return float(next(r['mean_delta'] for r in per_seed if r['trajectory'] == c
                        and r['policy'] == c and r['stage'] == stage and int(r['seed']) == seed))
                diffs.append(value(condition)-value('E21a'))
            comparisons.append(dict(condition=condition, reference='E21a', stage=stage,
                                    seed0=diffs[0], seed1=diffs[1], seed2=diffs[2], **interval(diffs)))
    write(root/'trajectory_paired.csv', comparisons)
    damage_rows = []
    costs = []
    # Single-coordinate oracle labels; not global optimality labels for sets.
    for condition in conditions:
        for seed in range(3):
            run = root/'runs'/f'{condition}-seed{seed}'
            ar = [r for r in read(run/'actions.csv') if r['policy'] == condition and int(r['selected'])]
            correct = [float(r['delta']) for r in ar if int(r['correct'])]
            wrong = [float(r['delta']) for r in ar if not int(r['correct'])]
            p = len(correct)/len(ar)
            gp = -statistics.mean(correct) if correct else 0.
            gm = max(0., statistics.mean(wrong)) if wrong else 0.
            threshold = gm/(gp+gm) if gp > 0 else None
            damage_rows.append(dict(condition=condition, seed=seed, selected_actions=len(ar), correct_count=len(correct),
                wrong_count=len(wrong), p_action=p, correct_mean_delta=-gp,
                wrong_mean_delta=statistics.mean(wrong) if wrong else '',
                empirical_G_plus=gp, empirical_G_minus=gm, empirical_threshold=threshold,
                mean_single_delta=statistics.mean(float(r['delta']) for r in ar),
                mean_positive_damage=statistics.mean(float(r['damage']) for r in ar),
                note='Descriptive plug-in only; no formal Stage A pass or set-optimality claim'))
            s = json.loads((run/'summary.json').read_text())
            costs.append(dict(condition=condition, seed=seed, training_forward_equivalents=s['training_forward_equivalents'],
                training_example_evaluations=s['training_forward_equivalents']*128,
                oracle_padded_example_evaluations=s['oracle_padded_example_evaluations'],
                elapsed_seconds=s['elapsed_seconds'], final_validation_loss=s['validation']['loss'],
                final_validation_accuracy=s['validation']['accuracy'], mean_fires=s['total_fires']/3000))
    write(root/'damage_diagnostics.csv', damage_rows)
    write(root/'costs_and_validation.csv', costs)
    historical = []
    previous = read(root.parent/'e17a-measurements-grid-20260911'/'per_endpoint.csv')
    thresholds = read(root.parent/'e17a-K128-k32-threshold-grid-20260911'/'per_seed.csv')
    for row in costs:
        c, seed = row['condition'], row['seed']
        if c in ('E21a', 'E21b'):
            k = 32 if c == 'E21a' else 16
            old = next(r for r in previous if int(r['K']) == 128 and int(r['k']) == k
                       and int(r['steps']) == 3000 and int(r['seed']) == seed)
        else:
            th = {'E21c': 12, 'E21d': 14, 'E21e': 16}[c]
            old = next(r for r in thresholds if int(r['threshold']) == th and int(r['seed']) == seed)
        historical.append(dict(condition=c, seed=seed,
            historical_validation_loss=float(old['validation_loss']),
            new_validation_loss=row['final_validation_loss'],
            delta_validation_loss=row['final_validation_loss']-float(old['validation_loss']),
            historical_validation_percent=float(old['validation_percent']),
            new_validation_percent=100*row['final_validation_accuracy'],
            historical_mean_fires=float(old['mean_fires']), new_mean_fires=row['mean_fires'],
            aggregate_equal=(row['final_validation_loss'] == float(old['validation_loss'])
                             and row['mean_fires'] == float(old['mean_fires']))))
    write(root/'historical_validation_comparison.csv', historical)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
    actual = [next(r for r in agg if r['trajectory'] == c and r['policy'] == c and r['stage'] == 'all') for c in conditions]
    for ax, key, title in ((axes[0], 'mean_delta', 'Actual set: loss change'),
                           (axes[1], 'mean_interaction', 'Set delta minus sum of single deltas')):
        means = [float(r[key+'_mean']) for r in actual]
        errors = [float(r[key+'_ci95_high'])-float(r[key+'_mean']) for r in actual]
        ax.errorbar(range(5), means, yerr=errors, fmt='o', capsize=4)
        ax.axhline(0, color='grey', lw=1)
        ax.set(xticks=range(5), xticklabels=conditions, title=title, ylabel='Oracle cross-entropy change')
        ax.grid(alpha=.2)
    for c in conditions:
        rows = [next(r for r in agg if r['trajectory'] == c and r['policy'] == c and r['stage'] == stage)
                for stage in ('early', 'middle', 'late')]
        axes[2].plot(range(3), [float(r['mean_delta_mean']) for r in rows], marker='o', label=c)
    axes[2].axhline(0, color='grey', lw=1)
    axes[2].set(xticks=range(3), xticklabels=['early', 'middle', 'late'], title='Actual set delta by training stage')
    axes[2].grid(alpha=.2)
    axes[2].legend()
    fig.suptitle('E21: independent 4,096-example Oracle; 3 seeds; seed-level t 95% intervals')
    fig.savefig(root/'oracle_comparison.png', dpi=160)
    fig.savefig(root/'oracle_comparison.svg')
    plt.close(fig)
    own = Path(__file__)
    (root/'analysis_source.py').write_bytes(own.read_bytes())
    (root/'analysis_manifest.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(own.read_bytes()).hexdigest(),
        base_manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        oracle_examples_total=sum(r['oracle_padded_example_evaluations'] for r in costs)), indent=2)+'\n')
    p = root/'README.md'
    text = p.read_text()
    if 'oracle_comparison.png' not in text:
        p.write_text(text+'\n補助解析: [比較図](oracle_comparison.png)、oracle_comparison.svg、trajectory_paired.csv、damage_diagnostics.csv、costs_and_validation.csv、historical_validation_comparison.csv。\n')
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'artifacts_sha256.json'}
    (root/'artifacts_sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
    print(json.dumps(dict(analysis_complete=True, runs=len(costs), oracle_examples=sum(r['oracle_padded_example_evaluations'] for r in costs)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
