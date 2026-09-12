"""E22: preregistered counter retention experiment with paired Oracle audits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import train
import run_e21_oracle as previous
from counter_retention import CounterBank, POLICIES, epoch, unit_checks, numpy_accumulate
from gpu_graph_optimizations import compact_epoch

HERE = Path(__file__).resolve().parent
if HERE.name == 'sources':
    HERE = HERE.parents[2]
base = previous.base
AUDIT_STEPS = previous.AUDIT_STEPS
OLD = HERE/'results/e21-oracle-20260912-r3'


def settings(condition, seed, data):
    a = previous.settings('E21a', seed, data)
    a.oracle_size = 4096
    return a


def candidate_sets(model, snap):
    ws, singles = [model.weights.clone()], []
    for pos, index in enumerate(snap['indices'].tolist()):
        current = int(model.weights[index])
        for target in (-1, 0, 1):
            if abs(current-target) != 1:
                continue
            w = model.weights.clone()
            w[index] = target
            edge = min(current, target)+1
            direction = 1 if target > current else -1
            singles.append(dict(index=index, current=current, target=target, row=len(ws),
                support=int(snap['c'][pos, edge])*direction, count=int(snap['counts'][pos, edge]),
                fresh_support=int(snap['fresh_c'][pos, edge])*direction,
                age=int(snap['prior']['age'][pos]), gap=int(snap['prior']['gap'][pos]),
                other_fires=int(snap['prior']['other_fires'][pos])))
            ws.append(w)
    ws.extend(snap['proposals'].unbind())
    return torch.stack(ws), singles


def oracle_event(model, snap, scale, condition, seed, step, oracle, out):
    ws, singles = candidate_sets(model, snap)
    before = model.weights.clone()
    rng, crng = torch.get_rng_state(), torch.cuda.get_rng_state()
    values = oracle.losses(ws)
    assert np.isfinite(values).all() and torch.equal(before, model.weights)
    assert torch.equal(rng, torch.get_rng_state()) and torch.equal(crng, torch.cuda.get_rng_state())
    delta = values-values[0]
    lookup = {(r['index'], r['target']): float(delta[r['row']]) for r in singles}
    best = {i: min([0.]+[lookup[(r['index'], r['target'])] for r in singles if r['index'] == i])
            for i in snap['indices'].tolist()}
    meta = dict(condition=condition, seed=seed, step=step,
                stage='early' if step <= 1000 else 'middle' if step <= 2000 else 'late')
    sets, actions = [], []
    for offset, policy in enumerate(('actual', 'fresh')):
        w = ws[-2+offset]
        changed = set((w != before).nonzero().flatten().tolist())
        ds = [lookup[(i, int(w[i]))] for i in changed]
        correct = sum(lookup[(i, int(w[i]))]-best[i] <= previous.TIE for i in changed)
        sets.append(dict(**meta, policy=policy, baseline_loss=float(values[0]), delta=float(delta[-2+offset]),
            fires=len(changed), improve=int(delta[-2+offset] < 0), single_delta_sum=sum(ds),
            interaction=float(delta[-2+offset])-sum(ds), single_correct=correct,
            single_damage=sum(max(0., d) for d in ds),
            regret_sum=sum(lookup[(i, int(w[i]))]-best[i] for i in changed),
            missed_gain=sum(-best[i] for i in best if i not in changed),
            action=';'.join(f'{i}:{int(w[i])}' for i in sorted(changed))))
        for pos, i in enumerate(snap['indices'].tolist()):
            target = int(w[i])
            d = lookup[(i, target)] if i in changed else 0.
            actions.append(dict(**meta, policy=policy, index=i, target=target, selected=int(i in changed),
                delta=d, best_delta=best[i], gain=-best[i], gain_bin=previous.gain_bin(-best[i]),
                regret=d-best[i], correct=int(d-best[i] <= previous.TIE), damage=max(0., d),
                age=int(snap['prior']['age'][pos]), gap=int(snap['prior']['gap'][pos]),
                reused=int(snap['prior']['counts'][pos].sum() > 0)))
    for r in singles:
        r.update(**meta, loss=float(values[r['row']]), delta=float(delta[r['row']]))
    torch.save(dict(weights=before, scale=scale, candidate_losses=torch.from_numpy(values), **snap), out/f'event-{step:04d}.pt')
    return sets, actions, singles


def preflight(root, data):
    base.initialize()
    checks = unit_checks()
    x, y, vx, vy, ox, oy, ids = previous.datasets(data)
    old_ids = torch.load(OLD/'data_ids.pt', weights_only=False)
    assert all(torch.equal(v, old_ids[k]) for k, v in ids.items())
    torch.save(ids, root/'data_ids.pt')
    rows = []
    for seed in range(3):
        a = settings('E22a', seed, data)
        m = base.ResidualTDT(seed, 8, 76, 'a8')
        ev = previous.engine.VariableEvaluator(m, x, y, 128)
        oe = previous.OracleEvaluator(m, ox, oy)
        old_run = OLD/'runs'/f'E21a-seed{seed}'
        old_ls = np.load(old_run/'candidate_losses.npy', mmap_mode='r')
        old_ix = np.load(old_run/'selected_indices.npy', mmap_mode='r')
        old_metrics = previous.read_csv(old_run/'metrics.csv')
        for condition in POLICIES:
            m = base.ResidualTDT(seed, 8, 76, 'a8')
            bank = CounterBank(m.num_params, condition)
            g, bg = base.generators(seed)
            scale, total = .02, 0
            for step in range(1, 4):
                rg, rbg = torch.Generator().set_state(g.get_state()), torch.Generator().set_state(bg.get_state())
                proposal, ns, stats, snap, encoded = epoch(m, x, y, a, g, scale, bg, ev, bank, step, total)
                losses = ev.last_losses.clone()
                nr = numpy_accumulate(snap['prior']['c'].numpy(), snap['prior']['counts'].numpy(),
                    snap['votes'].numpy(), snap['edges'].numpy())
                assert np.array_equal(nr[0], snap['c'].numpy()) and np.array_equal(nr[1], snap['counts'].numpy())
                assert nr[2] == stats['saturated_votes']
                class Recorded:
                    def evaluate(self, model, plan):
                        assert torch.equal(plan.indices, snap['indices'])
                        return losses, {}
                ref, _ = compact_epoch(m, x, y, a, rg, scale, rbg, Recorded())
                assert torch.equal(ref[0], snap['proposals'][1]) and ns == ref[3]
                assert torch.equal(g.get_state(), rg.get_state()) and torch.equal(bg.get_state(), rbg.get_state())
                assert np.array_equal(encoded.numpy().astype(np.int16)//2-1, snap['votes'].numpy())
                if condition == 'E22a':
                    assert torch.equal(proposal, ref[0])
                    assert np.array_equal(losses.numpy(), old_ls[step-1])
                    assert np.array_equal(snap['indices'].numpy(), old_ix[step-1])
                    assert scale == float(old_metrics[step-1]['scale'])
                if step == 3:
                    folder = root/f'preflight-{condition}-{seed}'
                    folder.mkdir()
                    gs, bs = g.get_state(), bg.get_state()
                    oracle_event(m, snap, scale, condition, seed, step, oe, folder)
                    assert torch.equal(gs, g.get_state()) and torch.equal(bs, bg.get_state())
                    saved = torch.load(folder/f'event-{step:04d}.pt', weights_only=False)
                    for offset, w in enumerate((m.weights, proposal, snap['proposals'][1])):
                        values = [F.cross_entropy(m(ox[j:j+256].cuda(), weights=w.cuda()), oy[j:j+256].cuda(),
                            reduction='none').double().sum().item() for j in range(0, 4096, 256)]
                        target = saved['candidate_losses'][0 if offset == 0 else -3+offset]
                        assert abs(sum(values)/4096-float(target)) <= previous.TIE
                changed = (m.weights != proposal).nonzero().flatten()
                total += len(changed)
                m.weights.copy_(proposal)
                scale = ns
            rows.append(dict(condition=condition, seed=seed, intervals=3, numpy_equal=True,
                             fresh_original_equal=True, oracle_reference_equal=True, rng_preserved=True))
            print(f'PREFLIGHT {condition} seed{seed} passed', flush=True)
        del ev, oe
        torch.cuda.empty_cache()
    base.dump(root/'preflight.json', dict(passed=True, unit_checks=checks, checks=rows,
        E21a_prefix_equal=True, oracle_ids_equal=True))


def worker(root, data, condition, seed):
    base.initialize()
    assert json.loads((root/'preflight.json').read_text())['passed']
    out = root/'runs'/f'{condition}-seed{seed}'
    out.mkdir(parents=True, exist_ok=False)
    events = out/'events'
    events.mkdir()
    a = settings(condition, seed, data)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    base.dump(out/'config.json', {**cfg, 'condition': condition, 'policy': POLICIES[condition], 'audit_steps': AUDIT_STEPS})
    x, y, vx, vy, ox, oy, _ = previous.datasets(data)
    m = base.ResidualTDT(seed, 8, 76, 'a8')
    base.dump(out/'initial_validation.json', base.evaluate(m, vx, vy))
    bank = CounterBank(m.num_params, condition)
    ev = previous.engine.VariableEvaluator(m, x, y, 128)
    oe = previous.OracleEvaluator(m, ox, oy)
    g, bg = base.generators(seed)
    scale, total = .02, 0
    ls = np.lib.format.open_memmap(out/'candidate_losses.npy', mode='w+', dtype='float32', shape=(3000, 256))
    ix = np.lib.format.open_memmap(out/'selected_indices.npy', mode='w+', dtype='int32', shape=(3000, 128))
    raw = np.lib.format.open_memmap(out/'encoded_votes.npy', mode='w+', dtype='uint8', shape=(3000, 128, 128))
    streams = {n: previous.CSVStream(out/f'{n}.csv') for n in ('metrics', 'firing', 'sets', 'actions', 'singles')}
    started = time.monotonic()
    for step in range(1, 3001):
        proposal, ns, stats, snap, encoded = epoch(m, x, y, a, g, scale, bg, ev, bank, step, total)
        ls[step-1], ix[step-1], raw[step-1] = ev.last_losses.numpy(), snap['indices'].numpy(), encoded.numpy()
        changed = (m.weights != proposal).nonzero().flatten()
        assert len(changed) <= 32 and bool(torch.all((m.weights[changed].int()-proposal[changed].int()).abs() == 1))
        if condition == 'E22a':
            assert torch.equal(proposal, snap['proposals'][1])
        if step in AUDIT_STEPS:
            gs, bs = g.get_state(), bg.get_state()
            tables = oracle_event(m, snap, scale, condition, seed, step, oe, events)
            assert torch.equal(gs, g.get_state()) and torch.equal(bs, bg.get_state())
            for name, rows in zip(('sets', 'actions', 'singles'), tables):
                streams[name].write(rows)
            torch.save(dict(generator=gs, batch_generator=bs), events/f'rng-{step:04d}.pt')
        streams['firing'].write([dict(step=step, action=';'.join(f'{int(i)}:{int(proposal[i])}' for i in changed))])
        total += len(changed)
        m.weights.copy_(proposal)
        row = dict(step=step, scale=scale, new_scale=ns, fires=len(changed), total_fires=total,
                   forward_equivalents=step*256, val_loss='', val_accuracy='', **stats)
        scale = ns
        if step % 500 == 0:
            val = base.evaluate(m, vx, vy)
            row.update(val_loss=val['loss'], val_accuracy=val['accuracy'])
            torch.save(dict(weights=m.weights, scale=scale, step=step, bank=bank.state_dict(),
                generator=g.get_state(), batch_generator=bg.get_state()), out/f'model-step{step}.pt')
        streams['metrics'].write([row])
        if step % 100 == 0:
            base.dump(out/'progress.json', dict(step=step, target=3000, elapsed_seconds=time.monotonic()-started,
                oracle_events=sum(s <= step for s in AUDIT_STEPS)))
            print(f'{condition} seed{seed} {step}/3000 elapsed={time.monotonic()-started:.1f}s', flush=True)
            ls.flush(); ix.flush(); raw.flush()
    for stream in streams.values():
        stream.close()
    ls.flush(); ix.flush(); raw.flush()
    base.dump(out/'summary.json', dict(complete=True, condition=condition, seed=seed, steps=3000,
        total_fires=total, oracle_events=60, oracle_padded_example_evaluations=oe.example_evaluations,
        training_forward_equivalents=768000, validation=base.evaluate(m, vx, vy),
        elapsed_seconds=time.monotonic()-started, test_evaluations=0))


def run(root, data):
    root.mkdir(parents=True, exist_ok=False)
    sources = root/'sources'
    sources.mkdir()
    e21 = json.loads((OLD/'manifest.json').read_text())
    for name in ('train.py', 'activation_quantization.py', 'residual_followup_models.py',
                 'gpu_evaluation_engines.py', 'gpu_graph_optimizations.py', 'run_e21_oracle.py'):
        assert base.sha(HERE/name) == e21['sources'][name]
    for p in HERE.glob('*.py'):
        shutil.copy2(p, sources/p.name)
    shutil.copy2(HERE/'E22_COUNTER_RETENTION_PROTOCOL.md', sources/'E22_COUNTER_RETENTION_PROTOCOL.md')
    shutil.copy2(HERE/'E22_COUNTER_RETENTION_PROTOCOL.md', root/'PROTOCOL.md')
    controls = {}
    for seed in range(3):
        for name in ('candidate_losses.npy', 'selected_indices.npy', 'metrics.csv', 'firing.csv', 'model-step3000.pt'):
            p = OLD/'runs'/f'E21a-seed{seed}'/name
            controls[str(p.relative_to(OLD))] = base.sha(p)
    manifest = dict(sources={p.name: base.sha(p) for p in sources.iterdir()}, controls=controls,
        data={p.name: base.sha(p) for p in (data/'MNIST/raw').glob('*-ubyte')},
        conditions=POLICIES, seeds=[0, 1, 2], steps=3000, workers=3, audit_steps=AUDIT_STEPS,
        python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
    assert manifest['data'] == e21['data']
    base.dump(root/'manifest.json', manifest)
    cmd = [sys.executable, '-B', str(sources/'run_e22_oracle.py')]
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    base.dump(root/'status.json', dict(complete=False, phase='preflight', completed=0, expected=15))
    subprocess.run(cmd+['preflight', '--root', str(root), '--data', str(data)], check=True, env=env)
    def job(condition, seed):
        with (root/f'{condition}-seed{seed}.log').open('w') as log:
            p = subprocess.run(cmd+['worker', '--root', str(root), '--data', str(data), '--condition', condition, '--seed', str(seed)],
                               stdout=log, stderr=subprocess.STDOUT, env=env)
        if p.returncode:
            raise RuntimeError(f'{condition} seed{seed} failed; see log')
        return f'{condition}-seed{seed}'
    done = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(job, c, s) for c in POLICIES for s in range(3)]
        for future in concurrent.futures.as_completed(futures):
            done.append(future.result())
            base.dump(root/'status.json', dict(complete=False, phase='training', completed=len(done), expected=15, runs=done))
            print(f'COMPLETED {len(done)}/15: {done[-1]}', flush=True)
    base.dump(root/'status.json', dict(complete=False, phase='audit', completed=15, expected=15, training_complete=True))
    subprocess.run([sys.executable, '-B', str(sources/'report_e22_oracle.py'), str(root), '--data', str(data)], check=True, env=env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('run', 'preflight', 'worker'))
    p.add_argument('--root', type=Path, default=HERE/'results/e22-counter-retention-20260912')
    p.add_argument('--data', type=Path, default=HERE/'data')
    p.add_argument('--condition', choices=POLICIES, default='E22a')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    try:
        if a.mode == 'worker':
            worker(a.root.resolve(), a.data.resolve(), a.condition, a.seed)
        else:
            globals()[a.mode](a.root.resolve(), a.data.resolve())
    except Exception as exc:
        if a.mode == 'run' and a.root.exists():
            base.dump(a.root/'failure.json', dict(error=repr(exc), time=time.time()))
        raise


if __name__ == '__main__':
    main()
