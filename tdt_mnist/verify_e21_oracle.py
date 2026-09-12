"""Independent post-run checks of E21 trained-state Oracle snapshots and tables."""
import argparse
import csv
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from run_e21_oracle import base, CONDITIONS, datasets, TIE


def main(root, data):
    base.initialize()
    assert json.loads((root/'audit.json').read_text())['passed']
    _, _, _, _, ox, oy, ids = datasets(data)
    saved_ids = torch.load(root/'data_ids.pt', weights_only=False)
    assert all(torch.equal(ids[k], saved_ids[k]) for k in ids)
    ox, oy = ox.cuda(), oy.cuda()
    checks = []
    for condition in CONDITIONS:
        for seed in range(3):
            out = root/'runs'/f'{condition}-seed{seed}'
            with (out/'sets.csv').open() as f:
                sets = list(csv.DictReader(f))
            with (out/'singles.csv').open() as f:
                singles = list(csv.DictReader(f))
            for step in (25, 1525, 2975):
                event = torch.load(out/'events'/f'event-{step:04d}.pt', weights_only=False)
                m = base.ResidualTDT(seed, 8, 76, 'a8')
                m.weights.copy_(event['weights'])
                policy_row = list(CONDITIONS).index(condition)
                proposal = event['proposals'][policy_row]
                rs = next(r for r in sets if int(r['step']) == step and r['policy'] == condition)
                changes = (proposal != m.weights).nonzero().flatten().tolist()
                recorded = [tuple(map(int, s.split(':'))) for s in rs['action'].split(';')] if rs['action'] else []
                assert recorded == [(i, int(proposal[i])) for i in changes]
                assert int(rs['fires']) == len(changes)
                source_losses = event['candidate_losses'].numpy()
                expected = [source_losses[0], source_losses[-5+policy_row]]
                candidates = [m.weights, proposal]
                sr = next(r for r in singles if int(r['step']) == step)
                single = m.weights.clone()
                single[int(sr['index'])] = int(sr['target'])
                candidates.append(single)
                expected.append(float(sr['loss']))
                observed = []
                for w in candidates:
                    gpu_weights = w.cuda()
                    values = [F.cross_entropy(m(ox[j:j+256], weights=gpu_weights), oy[j:j+256], reduction='none').double().sum().item()
                              for j in range(0, len(ox), 256)]
                    observed.append(sum(values)/len(ox))
                error = max(abs(a-b) for a, b in zip(expected, observed))
                delta_error = abs((observed[1]-observed[0])-float(rs['delta']))
                assert error <= TIE and delta_error <= TIE, (condition, seed, step, error, delta_error)
                assert abs(float(rs['interaction'])-(float(rs['delta'])-float(rs['single_delta_sum']))) < 1e-12
                checks.append(dict(condition=condition, seed=seed, step=step, loss_error=error, delta_error=delta_error))
    result = dict(passed=True, sampled_events=len(checks), candidates_evaluated=3*len(checks),
                  oracle_size=4096, split_ids_equal=True, max_loss_error=max(r['loss_error'] for r in checks),
                  max_delta_error=max(r['delta_error'] for r in checks), checks=checks)
    (root/'trained_oracle_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parent/'data')
    a = p.parse_args()
    main(a.root, a.data)
