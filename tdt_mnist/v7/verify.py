"""Read-only verification of saved evidence; no dataset/test access or new learning."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .cli import sha, write


def verify(root):
    root = Path(root)
    status = json.loads((root/'STATUS.json').read_text())
    assert status['status'] == 'complete', status
    sources = json.loads((root/'source_hashes.json').read_text())
    for name, digest in sources.items():
        assert sha(root/'sources'/name) == digest, name
    parents = {}
    for path in root.glob('parent-s*.json'):
        origin = json.loads(path.read_text())
        assert sha(path.with_suffix('.pt')) == origin['saved_sha256']
        seed = int(path.stem.split('-s')[1])
        parents[seed] = torch.load(path.with_suffix('.pt'), map_location='cpu', weights_only=False)
    id_files = list(root.rglob('data_ids.npz'))+list(root.rglob('ids-*.npz'))
    for path in id_files:
        with np.load(path) as data:
            p, a, s = [data[key] for key in ['P', 'A', 'S']]
            assert len(np.unique(np.concatenate([p, a, s]))) == len(p)+len(a)+len(s)
            assert all(bool(((ids >= 0) & (ids < 50000)).all()) for ids in [p, a, s])
    summary = json.loads((root/'summary.json').read_text())
    transitions = 0
    from experiment_v59 import OFF, SHAPES
    for run in summary.get('runs', []):
        assert run['status'] == 'complete'
        folder = root/f"s{run['seed']}-{run['arm']}"
        c = parents[run['seed']]['codes'].clone()
        scales = parents[run['seed']]['scales']
        events = [json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
        accepted = 0
        visited = {hashlib.sha256(c.numpy().tobytes()).hexdigest()}
        for step, event in enumerate(events, 1):
            l = (step-1) % 16
            assert event['step'] == step and event['layer'] == l
            for candidate in event['candidates']:
                keys = []
                for ll, v, u, sign in candidate:
                    ix = int(OFF[ll])+v*SHAPES[ll][1]+u
                    assert ll == l and sign in [-1, 1] and -1 <= int(c[ix])+sign <= 1
                    keys.append(ix)
                assert len(keys) == len(set(keys))
            if run['arm'] != 'nested':
                assert len(event['candidates']) == 8
                for candidate in event['candidates'][-2:]:
                    assert len(candidate) == 1
                    ll, v, u, _ = candidate[0]
                    assert c[int(OFF[ll])+v*SHAPES[ll][1]+u] == 0
                signatures = [tuple(map(tuple, cc)) for cc in event['candidates']]
                assert signatures[-1] not in signatures[:-1]
                assert signatures[-2] not in signatures[:-2]
                singles = [tuple(cc[0][:3]) for cc in event['candidates'] if len(cc) == 1]
                # Original nested duplicates are allowed; additional singletons cannot repeat any earlier edge.
                assert singles[-1] not in singles[:-1] and singles[-2] not in singles[:-2]
            else:
                assert len(event['candidates']) == 6
            correct = [s['correct'] for s in event['selection']]
            selected = max(range(len(correct)), key=lambda i: correct[i])
            assert selected == event['selected']
            take = event['after']['correct'] > event['before']['correct']
            assert event['accepted'] == take
            if take:
                accepted += 1
                for ll, v, u, sign in event['candidates'][selected]:
                    c[int(OFF[ll])+v*SHAPES[ll][1]+u] += sign
                    transitions += 1
                state_key = hashlib.sha256(c.numpy().tobytes()).hexdigest()
                assert state_key not in visited, 'Strict deterministic guard must not accept a revisited state'
                visited.add(state_key)
        end = torch.load(folder/'latest.pt', map_location='cpu', weights_only=False)
        assert torch.equal(c, end['codes']) and torch.equal(scales, end['scales'])
        assert len(events) == end['step'] == run['attempts']
        assert accepted == run['accepted']
        for l, evidence in enumerate(end['evidence']):
            visits = len([step for step in range(len(events)) if step % 16 == l])
            assert evidence['t'] == parents[run['seed']]['evidence'][l]['t']+visits
            assert torch.isfinite(evidence['first']).all() and torch.isfinite(evidence['second']).all()
        assert sum(int((v != 0).sum()) for v in [c]) == run['final_nonzero']
    for unit in summary.get('units', []):
        folder = root/f"s{unit['seed']}-l{unit['layer']:02d}"
        if summary.get('role') == 'development_only_timing_audit_same_initial_parents':
            pool = json.loads((folder/'pool_before_scores.json').read_text())['pool']
            assert unit['transitions'] == len(pool) <= 256
            assert unit['finite_suffix_calls'] <= 8*unit['receiver_count']
            continue
        generated = json.loads((folder/'generated_before_audit.json').read_text())
        for arm, edges in generated.items():
            keys = [tuple(e[:3]) for e in edges]
            assert len(keys) == len(set(keys))
        frozen = json.loads((folder/'selected_before_audit.json').read_text())
        for arm, selected in unit['selected'].items():
            assert selected['selected'] == frozen[arm]['selected']
            assert selected['accepted'] == (selected['after']['correct'] > selected['before']['correct'])
        rankings = json.loads((folder/'ranking_before_audit.json').read_text())
        assert rankings['O'] == rankings['P']
    result = dict(passed=True, source_files=len(sources), parents=len(parents), id_files=len(id_files),
                  replayed_accepted_transitions=transitions, full_guard_recomputed=False,
                  note='Artifact hashes, IDs, legal transitions, selection/guard reductions and terminal state replay; no claim of full forward replay.')
    write(root/'INTEGRITY.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+')
    args = parser.parse_args()
    for root in args.roots:
        print(root, verify(root))
