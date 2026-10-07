"""Reconstruct hash-verifiable E160 inputs only; never recreate missing results."""
import argparse
import json
from pathlib import Path
import shutil

from .cli import DEFAULT, HERE, parent, sample_ids, save_ids, sha, write


def recover(evidence, out, budget_path):
    import torch
    evidence, out, budget_path = map(Path, (evidence, out, budget_path))
    if out.exists() or budget_path.exists() or budget_path.with_suffix('.lock').exists():
        raise FileExistsError('Recovery requires new input directory and absent budget/lock')
    manifest = json.loads((evidence/'artifact_manifest.json').read_text())
    prefix = 'tdt_mnist/results/v7-e160/diagnostic/'
    def expected(name):
        return manifest[prefix+name]['sha256']
    for name in ['config.json', 'STATUS.json', 'environment.json', 'source_hashes.json']:
        if sha(evidence/'diagnostic'/name) != expected(name):
            raise ValueError(f'Historical evidence hash mismatch: {name}')
    status = json.loads((evidence/'diagnostic/STATUS.json').read_text())
    if status['status'] != 'complete':
        raise ValueError('Historical diagnostic must have completed')
    cfg = DEFAULT | json.loads((evidence/'diagnostic/config.json').read_text())
    if cfg['checkpoints']:
        raise ValueError('Only recorded initial parents can be reconstructed')
    sources = json.loads((evidence/'diagnostic/source_hashes.json').read_text())
    if sha(HERE/'experiment_v59.py') != sources['experiment_v59.py']:
        raise ValueError('Initial parent source differs')
    env = json.loads((evidence/'diagnostic/environment.json').read_text())
    for name, digest in env['train_data_sha256'].items():
        if sha(HERE/'data/MNIST/raw'/name) != digest:
            raise ValueError(f'MNIST differs: {name}')
    summary = json.loads((evidence/'summary.json').read_text())
    budget = summary['gpu_budget']
    handoff = json.loads((evidence/'handoff_state.json').read_text())
    if abs(sum(r['seconds'] for r in budget['runs'])-budget['charged_seconds']) > 1e-6:
        raise ValueError('Historical budget sum differs')
    if budget['charged_seconds'] != handoff['gpu_charged_seconds']:
        raise ValueError('Historical budget differs from handoff')
    out.mkdir(parents=True)
    shutil.copy2(evidence/'diagnostic/config.json', out/'config.json')
    originals = torch.randperm(60000, generator=torch.Generator().manual_seed(5900))[5000:55000]
    checked = {'config.json': expected('config.json')}
    for seed in cfg['parent_seeds']:
        parent(seed, cfg, out)
        for name in [f'parent-s{seed}.pt', f'parent-s{seed}.json']:
            if sha(out/name) != expected(name):
                raise ValueError(f'Regenerated parent differs: {name}')
            checked[name] = expected(name)
        for layer in cfg['layers']:
            unit = out/f's{seed}-l{layer:02d}'
            unit.mkdir()
            save_ids(unit, sample_ids(cfg['seed']+100*seed+layer, cfg), originals)
            for suffix in ['json', 'npz']:
                name = f'{unit.name}/data_ids.{suffix}'
                if sha(out/name) != expected(name):
                    raise ValueError(f'Regenerated IDs differ: {name}')
                checked[name] = expected(name)
    write(out/'RECONSTRUCTION.json', dict(
        role='reconstructed_inputs_only_not_recovered_results',
        original_diagnostic_status=status, diagnostic_summary_sha256=expected('summary.json'),
        verified_files=checked,
        evidence_files={str(evidence/name): sha(evidence/name) for name in
                        ['artifact_manifest.json', 'summary.json', 'handoff_state.json']},
        prior_gpu_charged_seconds=budget['charged_seconds']))
    write(budget_path, budget)
    return dict(verified_files=len(checked), charged_seconds=budget['charged_seconds'],
                remaining_seconds=cfg['gpu_budget_seconds']-budget['charged_seconds'])


def validate_reference(source):
    """Validate every regenerated input against its recorded historical digest."""
    source = Path(source)
    record = json.loads((source/'RECONSTRUCTION.json').read_text())
    if record['role'] != 'reconstructed_inputs_only_not_recovered_results':
        raise ValueError('Unexpected reconstruction role')
    if record['original_diagnostic_status']['status'] != 'complete':
        raise ValueError('Historical diagnostic was incomplete')
    for name, digest in record['verified_files'].items():
        if sha(source/name) != digest:
            raise ValueError(f'Reconstructed input changed: {name}')
    for name, digest in record['evidence_files'].items():
        if sha(name) != digest:
            raise ValueError(f'Historical evidence changed: {name}')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--budget', type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    print(json.dumps(recover(args.evidence, args.out, args.budget)))
