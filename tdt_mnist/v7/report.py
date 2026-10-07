"""Export small, auditable summaries from completed E160 runs (no model execution)."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import statistics


def read(p):
    return json.loads(Path(p).read_text())


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    Path(p).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def bootstrap_parent_difference(differences):
    """Enumerate n**n parent resamples; descriptive percentile interval, tiny n."""
    if not differences:
        return None
    import numpy as np
    n = len(differences)
    values = [mean([differences[i] for i in sample]) for sample in itertools.product(range(n), repeat=n)]
    return dict(mean=mean(differences), parent_differences=differences,
                percentile95=np.quantile(values, [.025, .975]).tolist(),
                note='Descriptive bootstrap of parents, only three initializations; not an established superiority claim.')


def export(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    completed = {}
    for name in ['cpu-smoke', 'gpu-smoke', 'development', 'diagnostic', 'training-smoke', 'training', 'pairs', 'reuse']:
        folder = root/name
        status = folder/'STATUS.json'
        if not status.exists():
            continue
        if read(status)['status'] != 'complete':
            raise ValueError(f'Cannot export incomplete results as complete: {name}')
        completed[name] = read(status)
        for file in ['summary.json', 'config.json', 'environment.json', 'STATUS.json', 'source_hashes.json',
                     'INTEGRITY.json', 'code.diff', 'tracked.diff', 'git.json', 'run.log']:
            p = folder/file
            if p.exists():
                manifest[str(p)] = dict(sha256=digest(p), bytes=p.stat().st_size)
        for pattern in ['parent-s*.json', 'parent-s*.pt', 's*-l*/data_ids.npz', 's*-l*/data_ids.json',
                        's*-l*/candidates.csv', 's*-l*/traces.json', 's*-l*/summary.json',
                        's*-l*/audit_pool.json', 's*-l*/generated_before_audit.json',
                        's*-l*/ranking_before_audit.json', 's*-l*/selected_before_audit.json',
                        's*/pairs.csv', 's*/pairs_before_audit.json', 's*/steps.jsonl', 's*/latest.pt',
                        's*/summary.json', 's*/ids-*.npz', 's*/data_ids.npz']:
            for p in folder.glob(pattern):
                manifest[str(p)] = dict(sha256=digest(p), bytes=p.stat().st_size)
    result = dict(statuses=completed, test_evaluations=0)
    if 'diagnostic' in completed:
        folder = root/'diagnostic'
        units = read(folder/'summary.json')['units']
        methods = ['R', 'S', 'F', 'O', 'P']
        quality, parent_means = {}, {}
        for seed in sorted({u['seed'] for u in units}):
            sub = [u for u in units if u['seed'] == seed]
            parent_means[str(seed)] = {m: {metric: mean([u['generation'][m]['A'][metric] for u in sub])
                for metric in ['ce_improvement_rate', 'accuracy_improvement_rate']} for m in methods}
        for m in methods:
            selected = [u['selected'][m] for u in units]
            accepted = [s for s in selected if s['accepted']]
            quality[m] = dict(A_ce_improvement_rate=mean([p[m]['ce_improvement_rate'] for p in parent_means.values()]),
                A_accuracy_improvement_rate=mean([p[m]['accuracy_improvement_rate'] for p in parent_means.values()]),
                accepted=len(accepted), selected=len(selected),
                accepted_validation_improved=sum(s['validation']['correct_gain'] > 0 for s in accepted),
                accepted_validation_worsened=sum(s['validation']['correct_gain'] < 0 for s in accepted),
                accepted_validation_tied=sum(s['validation']['correct_gain'] == 0 for s in accepted),
                accepted_lost_strict_improvement_alternate_shape=sum(s['alternate_train_correct_gain'] <= 0 for s in accepted))
        ranking = {m: {key: mean([u['ranking']['A'][m][key] for u in units])
            for key in ['ce_precision', 'accuracy_precision', 'pool_ce_recall', 'pool_accuracy_recall']}
            | dict(missed_best=sum(u['ranking']['A'][m]['missed_best'] for u in units))
            for m in ['R','S','F','O','P','small','raw']}
        rows = [row for p in folder.glob('s*-l*/candidates.csv') for row in csv.DictReader(p.open())]
        sample_count = len(rows)*read(folder/'config.json')['proposal_batch']
        numeric = dict(audited_union_candidates=len(rows), candidate_examples=sample_count,
            injection_prediction_mismatches=sum(int(row['P_injection_prediction_mismatches']) for row in rows),
            injection_bit_mismatches=sum(int(row['P_injection_bit_mismatches']) for row in rows),
            injection_max_logit_error=max(float(row['P_injection_max_error']) for row in rows),
            response_ce_mae=mean([u['approximation_ce_mae'] for u in units]),
            response_sign_errors=sum(u['approximation_sign_errors'] for u in units),
            response_sign_denominator=sum(u['ranking']['P']['F']['pool_transitions'] for u in units))
        costs = {group: {key: mean([u['costs'][group]['seconds'].get(key, 0.) for u in units])
            for key in sorted({k for u in units for k in u['costs'][group]['seconds']})}
            for group in units[0]['costs']}
        # Preserve unit values as well as equal-parent aggregates.
        compact_units = [{k: u[k] for k in ['seed','layer','generation','ranking','low_small_sensitivity',
            'approximation_ce_mae','approximation_sign_errors','boundary_strata']}
            | dict(commonality_saturated=u['commonality']['saturated'],
                   receiver_fraction=u['commonality']['receiver_fraction']) for u in units]
        result['diagnostic'] = dict(parents=parent_means, generation=quality, ranking=ranking, numerical=numeric,
            costs_mean_seconds=costs, units=compact_units,
            low_small_count=sum(u['low_small_sensitivity']['pool_count'] for u in units),
            low_small_ce_improving=sum(u['low_small_sensitivity']['ce_improving'] for u in units),
            low_small_accuracy_improving=sum(u['low_small_sensitivity']['accuracy_improving'] for u in units),
            hidden_units=sum(u['layer'] != 15 for u in units),
            hidden_saturated=sum(u['layer'] != 15 and u['commonality']['saturated'] for u in units),
            F_minus_S_A_ce_rate=bootstrap_parent_difference([p['F']['ce_improvement_rate']-p['S']['ce_improvement_rate'] for p in parent_means.values()]))
        result['parents'] = {p.stem: read(p) for p in folder.glob('parent-s*.json')}
        # Small literal candidate samples, deterministic first four per unit, never outcome-selected.
        sample = [row for p in sorted(folder.glob('s*-l*/candidates.csv')) for row in list(csv.DictReader(p.open()))[:4]]
        keys = list(dict.fromkeys(k for row in sample for k in row))
        with (out/'candidate_sample.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n'); w.writeheader(); w.writerows(sample)
    if 'training' in completed:
        runs = read(root/'training/summary.json')['runs']
        result['training'] = [{k: r[k] for k in ['seed','arm','status','seconds','overshoot_seconds','attempts','accepted',
            'initial_validation','final_validation','alternate_validation','final_train','openings','closings',
            'initial_nonzero','final_nonzero','measured_candidates','fixed_steps','max_vram_bytes',
            'seconds_per_measured_candidate','seconds_per_accept']}
            | dict(timing=r['meter']['seconds']) for r in runs]
        for row in result['training']:
            log = root/'training'/f"s{row['seed']}-{row['arm']}"/'steps.jsonl'
            events = [json.loads(line) for line in log.read_text().splitlines()]
            row['additional_selected'] = sum(e['selected'] >= 6 for e in events)
            row['additional_accepted'] = sum(e['selected'] >= 6 and e['accepted'] for e in events)
        differences = []
        for seed in sorted({r['seed'] for r in runs}):
            pair = {r['arm']: r for r in runs if r['seed']==seed}
            a, b = pair['nested_P2']['final_validation'], pair['nested_S2']['final_validation']
            differences.append(100*(a['correct']/a['n']-b['correct']/b['n']))
        result['training_P2_minus_S2_pp'] = bootstrap_parent_difference(differences)
    if 'pairs' in completed:
        rows = read(root/'pairs/summary.json')['rows']
        result['pairs'] = {m: dict(transitions=len([r for r in rows if r['arm']==m]),
            synergistic_improvements=sum(r['synergistic_improvement'] for r in rows if r['arm']==m),
            ce_improved=sum(r['delta_ce_ab'] < 0 for r in rows if r['arm']==m),
            negative_interactions=sum(r['interaction'] < 0 for r in rows if r['arm']==m))
            for m in ['path','random','sensitivity']}
        result['pairs']['rows'] = rows
    if 'reuse' in completed:
        result['reuse'] = read(root/'reuse/summary.json')
    budget = root/'gpu_budget.json'
    if budget.exists():
        result['gpu_budget'] = read(budget)
    save(out/'summary.json', result)
    save(out/'artifact_manifest.json', manifest)
    # Source/config/ID manifests are retained verbatim; binaries and all-candidate traces remain in ignored results.
    for name in completed:
        dest = out/name
        dest.mkdir(exist_ok=True)
        for file in ['config.json','STATUS.json','environment.json','INTEGRITY.json','source_hashes.json','git.json']:
            p = root/name/file
            if p.exists(): shutil.copy2(p, dest/file)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('tdt_mnist/results/v7-e160'))
    parser.add_argument('--out', type=Path, default=Path('doc/tdt-v7/evidence'))
    args = parser.parse_args()
    export(args.root, args.out)
