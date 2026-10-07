"""Export resumed E160 evidence without replacing the historical evidence."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import torch

from .cli import sha, write
from .proposals import Edge, top_unique
from .recover import validate_reference
from .verify import verify


def read(path):
    return json.loads(Path(path).read_text())


def mean(values):
    return statistics.mean(values)


def audit_reuse(root):
    """Recompute rankings and CE precision from the saved candidate records."""
    summary = read(root/'summary.json')
    cfg = read(root/'config.json')
    expected_units = {(s, l) for s in cfg['parent_seeds'] for l in cfg['layers']}
    assert len(summary['units']) == len(expected_units)
    assert {(u['seed'], u['layer']) for u in summary['units']} == expected_units
    checked = 0
    for unit in summary['units']:
        folder = root/f"s{unit['seed']}-l{unit['layer']:02d}"
        pool = [Edge(*e) for e in read(folder/'pool_before_scores.json')['pool']]
        ranking = [Edge(*e) for e in read(folder/'ranking_before_oracle.json')]
        rows = list(csv.DictReader((folder/'candidates.csv').open()))
        records = {Edge(*json.loads(r['edge'])): r for r in rows}
        assert len(records) == len(rows) == len(pool) == unit['transitions']
        assert set(pool) == set(records)
        parent = torch.load(root/f"parent-s{unit['seed']}.pt", weights_only=False)
        from experiment_v59 import OFF, SHAPES
        for e in pool:
            assert e.layer == unit['layer'] and e.sign in [-1, 1]
            assert 0 <= e.v < SHAPES[e.layer][0] and 0 <= e.u < SHAPES[e.layer][1]
            assert parent['codes'][int(OFF[e.layer])+e.v*SHAPES[e.layer][1]+e.u] == 0
            assert Edge(e.layer, e.v, e.u, -e.sign) in records
        estimated = {e: {'ce':float(r['estimated_ce_gain'])} for e, r in records.items()}
        assert ranking == top_unique(estimated, cfg['q'], 'ce')
        precision = mean([float(records[e]['actual_ce_gain']) > 0 for e in ranking])
        assert precision == unit['quality']['ce_precision']
        checked += len(rows)
    return dict(passed=True, transitions=checked, units=len(summary['units']),
                verified='legal zero transitions, paired signs, recorded ranking, CE precision; no forward replay')


def export(root, historical, out):
    root, historical, out = map(Path, (root, historical, out))
    out.mkdir(parents=True, exist_ok=True)
    old = read(historical/'summary.json')
    result = dict(historical_summary_sha256=sha(historical/'summary.json'),
                  test_evaluations=0, runs={}, gpu_budget=read(root/'gpu_budget.json'),
                  regeneration_budget=read(root/'regeneration_budget.json'),
                  input_reconstruction=validate_reference(root/'reconstructed-inputs'))
    manifest = {}
    for name in ['gpu-smoke-resumed', 'reuse', 'aux-k2', 'aux-lambda0']:
        folder = root/name
        integrity = verify(folder)
        dest = out/name
        dest.mkdir(exist_ok=True)
        for filename in ['config.json', 'STATUS.json', 'environment.json', 'source_hashes.json',
                         'INTEGRITY.json', 'git.json', 'run.log', 'reference_reconstruction.json']:
            if (folder/filename).exists():
                shutil.copy2(folder/filename, dest/filename)
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                manifest[str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
        summary = read(folder/'summary.json')
        entry = dict(status=read(folder/'STATUS.json'), integrity=integrity)
        if name == 'reuse':
            entry['candidate_integrity'] = audit_reuse(folder)
            units = []
            for u in summary['units']:
                costs = u['costs']
                shared = sum(costs['shared']['seconds'].values())
                finite = sum(costs['finite']['seconds'].values())
                q = sum(costs['finite_top_q_verification']['seconds'].values())
                suffix = costs['oracle']['seconds']['individual_injection_suffix']
                full = costs['oracle']['seconds']['individual_actual_weight_forward']
                units.append(dict(seed=u['seed'], layer=u['layer'], finite_calls=u['finite_suffix_calls'],
                    individual_calls=u['direct_suffix_calls'], shared_seconds=shared,
                    finite_seconds=shared+finite+q, suffix_seconds=shared+suffix+q,
                    full_seconds=shared+full, quality=u['quality']))
            entry['units'] = units
            entry['by_layer'] = {str(layer): {key:mean([u[key] for u in units if u['layer']==layer])
                for key in ['finite_seconds', 'suffix_seconds', 'full_seconds']}
                for layer in sorted({u['layer'] for u in units})}
            entry['timing_note'] = ('Finite includes shared trace/receivers, table, scoring and Q actual verification. '
                'Suffix includes shared cost and the same Q verification cost for a matched verification budget. '
                'Full includes shared cost and all 256 actual weight forwards (no repeat Q needed). '
                'Sorting/serialization outside timed sections are included only in command wall time. '
                'Fixed order, one measurement per parent/layer; includes first-unit cold overhead.')
        elif name.startswith('aux-'):
            units = summary['units']
            entry['parents'] = {str(seed): {m: {key:mean([u['generation'][m]['A'][key]
                for u in units if u['seed']==seed]) for key in ['ce_improvement_rate','accuracy_improvement_rate']}
                for m in ['R','S','F','O','P']} for seed in sorted({u['seed'] for u in units})}
            entry['generation'] = {m: {key:mean([p[m][key] for p in entry['parents'].values()])
                for key in ['ce_improvement_rate','accuracy_improvement_rate']} |
                dict(accepted=sum(u['selected'][m]['accepted'] for u in units)) for m in ['R','S','F','O','P']}
            entry['units'] = [{k:u[k] for k in ['seed','layer','generation','ranking']} for u in units]
            old_units = {(u['seed'],u['layer']):u for u in old['diagnostic']['units']}
            entry['unchanged_control_quality_matches'] = all(u['generation'][m] ==
                old_units[u['seed'],u['layer']]['generation'][m] for u in units for m in ['R','S','F'])
            reference = root/'reconstructed-inputs'
            entry['parents_and_ids_match'] = all(sha(folder/p.relative_to(reference)) == sha(p)
                for pattern in ['parent-s*.pt','s*-l*/data_ids.npz'] for p in reference.glob(pattern))
            assert entry['parents_and_ids_match'], f'Parent/ID mismatch: {name}'
            assert entry['unchanged_control_quality_matches'], f'Control quality changed: {name}'
        else:
            entry['summary'] = summary
        result['runs'][name] = entry
    write(out/'summary.json', result)
    write(out/'artifact_manifest.json', manifest)
    write(out/'final_source_hashes.json', {str(p):sha(p) for p in sorted(Path('tdt_mnist/v7').rglob('*'))
          if p.is_file() and p.suffix in ['.py','.json']})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='tdt_mnist/results/v7-e160')
    parser.add_argument('--historical', default='doc/tdt-v7/evidence')
    parser.add_argument('--out', default='doc/tdt-v7/evidence/resumed')
    args = parser.parse_args()
    export(args.root, args.historical, args.out)
