"""E21: observational Oracle audit of the unchanged v5.7 learning rule."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import argparse
import concurrent.futures
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import train
import run_e17a_measurements_grid as engine
from allocation_engines import private_function
from gpu_graph_optimizations import compact_epoch
from gpu_evaluation_engines import GPUEvaluator

HERE = Path(__file__).resolve().parent
if HERE.name == 'sources':
    HERE = HERE.parents[2]
base = engine.base
CONDITIONS = {'E21a': (32, 8), 'E21b': (16, 8), 'E21c': (32, 12),
              'E21d': (32, 14), 'E21e': (32, 16)}
AUDIT_STEPS = tuple(range(25, 3001, 50))
TIE = 1e-5


def settings(condition, seed, data):
    k, threshold = CONDITIONS[condition]
    a = engine.settings(seed, k, 128, data)
    a.threshold = threshold
    a.steps = 3000
    return a


def datasets(data):
    from torchvision.datasets import MNIST
    a = settings('E21a', 0, data)
    (x, y), (vx, vy), _ = base.load_data(a, torch.device('cpu'))
    raw = MNIST(data, train=True, download=False)
    ids = torch.randperm(len(raw), generator=torch.Generator().manual_seed(0))
    vi, ti, oi = ids[:1000], ids[1000:11000], ids[11000:15096]
    assert len(set(vi.tolist()) | set(ti.tolist()) | set(oi.tolist())) == 15096
    ox = F.adaptive_avg_pool2d(raw.data[oi].float().unsqueeze(1)/255., (9, 10))
    ox = ((ox-.1307)/.3081).flatten(1)
    return x, y, vx, vy, ox, raw.targets[oi], dict(validation=vi, training=ti, oracle=oi)


class OracleEvaluator(GPUEvaluator):
    """Fixed CUDA graph: 16 weight candidates x 256 shared audit examples."""
    def __init__(self, model, x, y):
        super().__init__(model, x, y, 'gpu_batched')
        self.n = 16
        self.weights_buffer = self.base.expand(self.n, -1).clone()
        self.x_buffer = torch.zeros((256, 90), device='cuda')
        self.y_buffer = torch.zeros(256, dtype=torch.long, device='cuda')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_output = self.forward()
        torch.cuda.synchronize()
        self.example_evaluations = 0

    def forward(self):
        # Same GEMM shape as the reference; batched GEMM crossed A8 rounding boundaries.
        losses = []
        for candidate in range(self.n):
            weights = self.weights_buffer[candidate]
            def linear(z, l):
                w = weights[self.offsets[l]:self.offsets[l+1]].view(self.shapes[l])
                return F.linear(self.q(z), w)
            h = linear(self.x_buffer, 0)
            for b in range(self.blocks):
                h = h + linear(F.relu(linear(self.norm(h), 1+2*b)), 2+2*b)
            logits = linear(self.norm(h), len(self.shapes)-1)
            losses.append(F.cross_entropy(logits, self.y_buffer, reduction='none').double().sum())
        return torch.stack(losses)

    @torch.no_grad()
    def losses(self, candidates):
        assert len(self.x) % 256 == 0
        result = []
        for start in range(0, len(candidates), self.n):
            c = candidates[start:start+self.n]
            padded = torch.cat((c, c[-1:].expand(self.n-len(c), -1)))
            self.weights_buffer.copy_(padded.cuda().float()*self.scales)
            sums = torch.zeros(self.n, device='cuda', dtype=torch.float64)
            for offset in range(0, len(self.x), 256):
                self.x_buffer.copy_(self.x[offset:offset+256])
                self.y_buffer.copy_(self.y[offset:offset+256])
                self.graph.replay()
                sums.add_(self.graph_output)
            result.extend((sums[:len(c)]/len(self.x)).cpu().tolist())
        self.example_evaluations += math.ceil(len(candidates)/self.n)*self.n*len(self.x)
        return np.asarray(result, dtype=np.float64)


def candidates(model, plan, evidence, counts, scale):
    rows = [model.weights.clone()]
    singles = []
    for pos, i in enumerate(plan.indices.tolist()):
        current = int(model.weights[i])
        for target in (-1, 0, 1):
            if abs(target-current) != 1:
                continue
            w = model.weights.clone()
            w[i] = target
            edge = min(current, target)+1
            support = int(evidence[pos, edge])*(1 if target > current else -1)
            singles.append(dict(index=i, position=pos, current=current, target=target,
                                support=support, count=int(counts[pos, edge]),
                                score=support*scale/max(1, int(counts[pos, edge])), row=len(rows)))
            rows.append(w)
    sets = {}
    for condition, (k, threshold) in CONDITIONS.items():
        local, _ = train.select_actions(model.weights[plan.indices], evidence, counts,
            torch.arange(128), threshold, k, scale)
        w = model.weights.clone()
        w[plan.indices] = local
        sets[condition] = len(rows)
        rows.append(w)
    return torch.stack(rows), singles, sets


def gain_bin(gain):
    return ('very_small' if gain <= 1e-5 else 'small' if gain <= 1e-4
            else 'medium' if gain <= 1e-3 else 'large')


def audit_event(model, plan, trace, scale, proposal, condition, seed, step, oracle, out):
    evidence = trace['counters'][-1]
    counts = torch.stack([(plan.edges == edge).sum(0) for edge in (0, 1)], dim=1).int()
    ws, singles, sets = candidates(model, plan, evidence, counts, scale)
    assert torch.equal(ws[sets[condition]], proposal)
    before = model.weights.clone()
    rng, crng = torch.get_rng_state(), torch.cuda.get_rng_state()
    values = oracle.losses(ws)
    assert np.isfinite(values).all()
    assert torch.equal(before, model.weights)
    assert torch.equal(rng, torch.get_rng_state()) and torch.equal(crng, torch.cuda.get_rng_state())
    delta = values-values[0]
    single_lookup = {(r['index'], r['target']): float(delta[r['row']]) for r in singles}
    best = {i: min([0.] + [single_lookup[(r['index'], r['target'])]
            for r in singles if r['index'] == i]) for i in plan.indices.tolist()}
    meta = dict(trajectory=condition, seed=seed, step=step, stage=('early' if step <= 1000 else 'middle' if step <= 2000 else 'late'))
    set_rows, action_rows = [], []
    for policy, row in sets.items():
        w = ws[row]
        changed = (w != before).nonzero().flatten().tolist()
        ds = [single_lookup[(i, int(w[i]))] for i in changed]
        correct = [single_lookup[(i, int(w[i]))]-best[i] <= TIE for i in changed]
        sr = dict(**meta, policy=policy, actual=int(policy == condition), baseline_loss=float(values[0]),
            fires=len(changed), delta=float(delta[row]), improve=int(delta[row] < 0),
            single_delta_sum=sum(ds), interaction=float(delta[row])-sum(ds),
            single_correct=sum(correct), single_improve=sum(d < 0 for d in ds),
            single_damage=sum(max(0., d) for d in ds),
            regret_sum=sum(single_lookup[(i, int(w[i]))]-best[i] for i in changed),
            missed_gain=sum(-best[i] for i in plan.indices.tolist() if i not in changed),
            action=';'.join(f'{i}:{int(w[i])}' for i in changed))
        set_rows.append(sr)
        for i in plan.indices.tolist():
            target = int(w[i])
            d = single_lookup[(i, target)] if i in changed else 0.
            action_rows.append(dict(**meta, policy=policy, index=i, target=target,
                selected=int(i in changed), delta=d, best_delta=best[i], gain=-best[i],
                gain_bin=gain_bin(-best[i]), regret=d-best[i], correct=int(d-best[i] <= TIE), damage=max(0., d)))
    for r in singles:
        r.update(**meta, delta=float(delta[r['row']]), loss=float(values[r['row']]))
    torch.save(dict(weights=before, indices=plan.indices, evidence=evidence, counts=counts,
                    scale=scale, proposals=ws[-5:], candidate_losses=torch.from_numpy(values)), out/f'event-{step:04d}.pt')
    return set_rows, action_rows, singles


def preflight(root, data):
    base.initialize()
    x, y, vx, vy, ox, oy, ids = datasets(data)
    torch.save(ids, root/'data_ids.pt')
    checks = []
    for seed in range(3):
        for condition in CONDITIONS:
            a = settings(condition, seed, data)
            m = base.ResidualTDT(seed, 8, 76, 'a8')
            g, bg = base.generators(seed)
            ev = engine.VariableEvaluator(m, x, y, 128)
            trace = {}
            rg = torch.Generator().set_state(g.get_state())
            rbg = torch.Generator().set_state(bg.get_state())
            result, _ = compact_epoch(m, x, y, a, g, .02, bg, ev, trace)
            ev.mode = 'gpu_batched'
            eager, _ = ev.evaluate(m, ev.last_plan)
            assert torch.equal(eager, torch.tensor(trace['losses']))
            cursor = 0
            def recorded_loss(model, bx, by, weights=None):
                nonlocal cursor
                assert torch.equal(weights[ev.last_plan.indices], ev.last_plan.codes[cursor])
                assert torch.equal(bx, x[ev.last_plan.batches[cursor//2]])
                assert torch.equal(by, y[ev.last_plan.batches[cursor//2]])
                value = eager[cursor]
                cursor += 1
                return value
            ref = private_function(train.epoch, {'loss': recorded_loss})(m, x, y, a, rg, .02, rbg)
            assert cursor == 256
            assert torch.equal(result[0], ref[0]) and result[2:] == ref[2:]
            assert torch.equal(g.get_state(), rg.get_state()) and torch.equal(bg.get_state(), rbg.get_state())
            oe = OracleEvaluator(m, ox, oy)
            # Baseline, one legal update and the actual full set, padded/reordered.
            single = m.weights.clone()
            i = int(ev.last_plan.indices[0])
            single[i] = 0 if int(single[i]) else 1
            ws = torch.stack((m.weights, single, result[0], m.weights))
            losses = oe.losses(ws)
            sequential = []
            for w in ws:
                ls = [F.cross_entropy(m(ox[j:j+256].cuda(), weights=w.cuda()), oy[j:j+256].cuda(), reduction='none').double().sum().item()
                      for j in range(0, len(ox), 256)]
                sequential.append(sum(ls)/len(ox))
            err = float(np.max(np.abs(losses-np.asarray(sequential))))
            delta_err = float(np.max(np.abs((losses-losses[0])-(np.asarray(sequential)-sequential[0]))))
            assert err <= TIE and delta_err <= TIE, (err, delta_err)
            reverse = oe.losses(ws.flip(0))[::-1]
            assert np.array_equal(losses, reverse) and losses[0] == losses[3]
            split = np.concatenate([oe.losses(ws[:2]), oe.losses(ws[2:])])
            assert np.array_equal(losses, split)
            # Full observer check, plus one continuation vs original no-observer path.
            temp = root/f'preflight-{condition}-{seed}'
            temp.mkdir()
            gs, bs = g.get_state(), bg.get_state()
            audit_event(m, ev.last_plan, trace, .02, result[0], condition, seed, 1, oe, temp)
            assert torch.equal(gs, g.get_state()) and torch.equal(bs, bg.get_state())
            checks.append(dict(condition=condition, seed=seed, graph_eager_equal=True,
                original_epoch_equal=True, oracle_sequential_max_error=err, oracle_delta_max_error=delta_err,
                oracle_order_chunk_equal=True, observer_state_rng_unchanged=True))
            del ev, oe
            torch.cuda.empty_cache()
            print(f'PREFLIGHT {condition} seed{seed} passed oracle error={err:.3g}', flush=True)
    base.dump(root/'preflight.json', dict(passed=True, checks=checks, oracle_size=4096, split_disjoint=True))


class CSVStream:
    def __init__(self, path):
        self.file = path.open('w', newline='')
        self.writer = None
    def write(self, rows):
        if not rows:
            return
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(rows[0]))
            self.writer.writeheader()
        self.writer.writerows(rows)
        self.file.flush()
    def close(self):
        self.file.close()


def worker(root, data, condition, seed):
    base.initialize()
    assert json.loads((root/'preflight.json').read_text())['passed']
    a = settings(condition, seed, data)
    out = root/'runs'/f'{condition}-seed{seed}'
    out.mkdir(parents=True, exist_ok=False)
    events = out/'events'
    events.mkdir()
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    base.dump(out/'config.json', {**cfg, 'experiment': condition, 'oracle_size': 4096, 'audit_steps': AUDIT_STEPS})
    x, y, vx, vy, ox, oy, _ = datasets(data)
    m = base.ResidualTDT(seed, 8, 76, 'a8')
    base.dump(out/'initial_validation.json', base.evaluate(m, vx, vy))
    ev = engine.VariableEvaluator(m, x, y, 128)
    oe = OracleEvaluator(m, ox, oy)
    g, bg = base.generators(seed)
    scale = .02
    losses = np.lib.format.open_memmap(out/'candidate_losses.npy', mode='w+', dtype='float32', shape=(3000, 256))
    indices_log = np.lib.format.open_memmap(out/'selected_indices.npy', mode='w+', dtype='int32', shape=(3000, 128))
    streams = {name: CSVStream(out/f'{name}.csv') for name in ('metrics', 'firing', 'sets', 'actions', 'singles')}
    total = 0
    started = time.monotonic()
    for step in range(1, 3001):
        trace = {} if step in AUDIT_STEPS else None
        (proposal, indices, stats, new_scale), _ = compact_epoch(m, x, y, a, g, scale, bg, ev, trace)
        losses[step-1] = ev.last_losses.numpy()
        indices_log[step-1] = indices.numpy()
        changed = (m.weights != proposal).nonzero().flatten()
        assert len(changed) == stats['fires'] <= a.max_fires
        assert bool(torch.all((proposal[changed].int()-m.weights[changed].int()).abs() == 1))
        if trace is not None:
            gs, bs = g.get_state(), bg.get_state()
            sets, actions, singles = audit_event(m, ev.last_plan, trace, scale, proposal, condition, seed, step, oe, events)
            assert torch.equal(gs, g.get_state()) and torch.equal(bs, bg.get_state())
            torch.save(dict(generator=gs, batch_generator=bs), events/f'rng-{step:04d}.pt')
            streams['sets'].write(sets)
            streams['actions'].write(actions)
            streams['singles'].write(singles)
        streams['firing'].write([dict(step=step, action=';'.join(f'{int(i)}:{int(proposal[i])}' for i in changed))])
        total += len(changed)
        m.weights.copy_(proposal)
        row = dict(step=step, scale=scale, new_scale=new_scale, fires=len(changed), total_fires=total,
                   forward_equivalents=step*256, val_loss='', val_accuracy='', saturation_rate=stats['saturation_rate'])
        scale = new_scale
        if step % 500 == 0:
            val = base.evaluate(m, vx, vy)
            row.update(val_loss=val['loss'], val_accuracy=val['accuracy'])
            torch.save(dict(weights=m.weights, step=step, scale=scale, generator=g.get_state(), batch_generator=bg.get_state()), out/f'model-step{step}.pt')
        streams['metrics'].write([row])
        if step % 100 == 0:
            base.dump(out/'progress.json', dict(step=step, target=3000, elapsed_seconds=time.monotonic()-started,
                                              oracle_events=sum(s <= step for s in AUDIT_STEPS)))
            print(f'{condition} seed{seed} {step}/3000 elapsed={time.monotonic()-started:.1f}s', flush=True)
            losses.flush()
            indices_log.flush()
    for stream in streams.values():
        stream.close()
    losses.flush()
    indices_log.flush()
    base.dump(out/'summary.json', dict(complete=True, condition=condition, seed=seed, steps=3000,
        total_fires=total, oracle_events=60, oracle_padded_example_evaluations=oe.example_evaluations,
        training_forward_equivalents=768000, validation=base.evaluate(m, vx, vy),
        elapsed_seconds=time.monotonic()-started, test_evaluations=0))


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ci(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 4.302652729911275*sd/math.sqrt(3)
    return dict(mean=mean, sd=sd, ci95_low=mean-half, ci95_high=mean+half)


def report(root, data):
    base.initialize()
    _, _, vx, vy, _, _, _ = datasets(data)
    per_seed, action_summary = [], []
    for condition in CONDITIONS:
        for seed in range(3):
            out = root/'runs'/f'{condition}-seed{seed}'
            summary = json.loads((out/'summary.json').read_text())
            assert summary['complete'] and summary['oracle_events'] == 60
            m = base.ResidualTDT(seed, 8, 76, 'a8')
            metrics, fires = read_csv(out/'metrics.csv'), read_csv(out/'firing.csv')
            ls = np.load(out/'candidate_losses.npy', mmap_mode='r')
            ix = np.load(out/'selected_indices.npy', mmap_mode='r')
            assert len(metrics) == len(fires) == 3000 and np.isfinite(ls).all()
            scale, total = .02, 0
            for step, (metric, fire) in enumerate(zip(metrics, fires), 1):
                assert int(metric['step']) == int(fire['step']) == step
                assert float(metric['scale']) == scale
                delta = np.abs(ls[step-1, ::2]-ls[step-1, 1::2])
                scale = max(1e-5, .9*scale+.1*float(np.sort(delta)[64]))
                assert scale == float(metric['new_scale'])
                changes = [tuple(map(int, part.split(':'))) for part in fire['action'].split(';')] if fire['action'] else []
                assert len(changes) == int(metric['fires']) <= CONDITIONS[condition][0]
                assert len({i for i, _ in changes}) == len(changes)
                if step in AUDIT_STEPS:
                    saved = torch.load(out/'events'/f'event-{step:04d}.pt', weights_only=False)
                    assert torch.equal(saved['weights'], m.weights)
                    assert np.array_equal(saved['indices'].numpy(), ix[step-1])
                for i, target in changes:
                    assert i in ix[step-1] and abs(int(m.weights[i])-target) == 1
                    m.weights[i] = target
                total += len(changes)
                assert total == int(metric['total_fires'])
            final = torch.load(out/'model-step3000.pt', weights_only=False)
            assert torch.equal(final['weights'], m.weights) and final['scale'] == scale
            assert total == summary['total_fires']
            assert base.evaluate(m, vx, vy) == summary['validation']
            rows = read_csv(out/'sets.csv')
            assert len(rows) == 300
            assert sorted({int(r['step']) for r in rows}) == list(AUDIT_STEPS)
            for policy in CONDITIONS:
                for stage in ('all', 'early', 'middle', 'late'):
                    rs = [r for r in rows if r['policy'] == policy and (stage == 'all' or r['stage'] == stage)]
                    fired = [r for r in rs if int(r['fires']) > 0]
                    nf = sum(int(r['fires']) for r in rs)
                    per_seed.append(dict(trajectory=condition, seed=seed, policy=policy, stage=stage,
                        events=len(rs), fired_events=len(fired), mean_delta=statistics.mean(float(r['delta']) for r in rs),
                        fire_mean_delta=statistics.mean(float(r['delta']) for r in fired) if fired else 0.,
                        improve_rate=statistics.mean(int(r['improve']) for r in fired) if fired else 0.,
                        mean_fires=statistics.mean(int(r['fires']) for r in rs),
                        mean_interaction=statistics.mean(float(r['interaction']) for r in rs),
                        single_correct_rate=sum(int(r['single_correct']) for r in rs)/nf if nf else 0.,
                        mean_regret=sum(float(r['regret_sum']) for r in rs)/nf if nf else 0.,
                        mean_damage=sum(float(r['single_damage']) for r in rs)/nf if nf else 0.,
                        mean_missed_gain=statistics.mean(float(r['missed_gain']) for r in rs)))
            acts = read_csv(out/'actions.csv')
            for policy in CONDITIONS:
                for selected in (0, 1):
                    for bin_name in ('very_small', 'small', 'medium', 'large'):
                        ar = [r for r in acts if r['policy'] == policy and int(r['selected']) == selected and r['gain_bin'] == bin_name]
                        if ar:
                            action_summary.append(dict(trajectory=condition, seed=seed, policy=policy, selected=selected,
                                gain_bin=bin_name, count=len(ar), accuracy=statistics.mean(int(r['correct']) for r in ar),
                                mean_regret=statistics.mean(float(r['regret']) for r in ar),
                                mean_damage=statistics.mean(float(r['damage']) for r in ar),
                                gain_weighted_regret=sum(float(r['gain'])*float(r['regret']) for r in ar)/max(1e-300, sum(float(r['gain']) for r in ar))))
    base.write_csv(root/'per_seed.csv', per_seed)
    base.write_csv(root/'gain_bins.csv', action_summary)
    aggregate = []
    measures = ('mean_delta', 'fire_mean_delta', 'improve_rate', 'mean_fires', 'mean_interaction',
                'single_correct_rate', 'mean_regret', 'mean_damage', 'mean_missed_gain')
    for trajectory in CONDITIONS:
        for policy in CONDITIONS:
            for stage in ('all', 'early', 'middle', 'late'):
                rs = [r for r in per_seed if r['trajectory'] == trajectory and r['policy'] == policy and r['stage'] == stage]
                row = dict(trajectory=trajectory, policy=policy, stage=stage)
                for key in measures:
                    row.update({key+'_'+k: v for k, v in ci([r[key] for r in rs]).items()})
                aggregate.append(row)
    base.write_csv(root/'aggregate.csv', aggregate)
    paired = []
    for trajectory in CONDITIONS:
        for policy in CONDITIONS:
            if policy == 'E21a':
                continue
            diffs = []
            for seed in range(3):
                rs = [r for r in per_seed if r['trajectory'] == trajectory and r['seed'] == seed and r['stage'] == 'all']
                diffs.append(next(r['mean_delta'] for r in rs if r['policy'] == policy)-next(r['mean_delta'] for r in rs if r['policy'] == 'E21a'))
            paired.append(dict(trajectory=trajectory, policy=policy, reference='E21a', **ci(diffs)))
    base.write_csv(root/'same_state_paired.csv', paired)
    manifest = json.loads((root/'manifest.json').read_text())
    for name, digest in manifest['sources'].items():
        assert base.sha(root/'sources'/name) == digest
    for name, digest in manifest['data'].items():
        assert base.sha(data/'MNIST/raw'/name) == digest
    lines = ['# E21 Oracle再評価', '', 'E17a / K128 / b128 / 3,000区間 / 各3seed。独立4096例、60監査区間/run。', '',
             '主表は実適用集合。ΔはOracle損失の更新後−更新前（負が改善）。CIは3seed平均のt区間。', '',
             '| 条件 | k | Θ | 平均Δ | 95% CI | 発火時改善率 | 監査区間平均発火数 |',
             '|---|---:|---:|---:|---|---:|---:|']
    for r in aggregate:
        if r['trajectory'] == r['policy'] and r['stage'] == 'all':
            k, th = CONDITIONS[r['policy']]
            lines.append(f"| {r['policy']} | {k} | {th} | {r['mean_delta_mean']:.7f} | [{r['mean_delta_ci95_low']:.7f}, {r['mean_delta_ci95_high']:.7f}] | {r['improve_rate_mean']:.2%} | {r['mean_fires_mean']:.3f} |")
    lines += ['', '学習15run・45,000区間・11,520,000候補forward相当。900監査区間・4,500集合評価。',
        'Oracleは採否に介入しない。test再評価なし。全区間の重み再構成、S更新、保存validation、ソース/データハッシュを確認。',
        '', '固定Oracle集合・3seedの探索的結果。多重比較補正、母集団Oracle誤差、Stage A正式合格、大域収束の保証は含まない。',
        '同状態比較は同じtrajectory内の仮選別比較であり、別条件の将来学習経路を予測するものではない。',
        'interactionは実集合Δと単独Δ和の差であり、資料の摂動対R_intとは異なる。',
        '', '詳細: aggregate.csv（stage別含む）、per_seed.csv、same_state_paired.csv、gain_bins.csv、各runのsets/actions/singles.csvとevents/。']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    base.dump(root/'audit.json', dict(passed=True, runs=15, intervals=45000, events=900,
        final_weights_reconstructed=True, scale_reconstructed=True, validation_reproduced=True,
        source_data_hashes_equal=True, test_evaluations=0))
    base.dump(root/'status.json', dict(complete=True, completed=15, expected=15, report_complete=True))
    base.dump(root/'artifacts_sha256.json', {str(p.relative_to(root)): base.sha(p)
        for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'artifacts_sha256.json'})
    print('\n'.join(lines), flush=True)


def run(root, data):
    root.mkdir(parents=True, exist_ok=False)
    sources = root/'sources'
    sources.mkdir()
    old = json.loads((HERE/'results/e17a-measurements-grid-20260911/manifest.json').read_text())
    for name, digest in old['sources'].items():
        if name.endswith('.py'):
            assert base.sha(HERE/name) == digest, name
    for path in HERE.glob('*.py'):
        shutil.copy2(path, sources/path.name)
    shutil.copy2(HERE/'E21_ORACLE_PROTOCOL.md', sources/'E21_ORACLE_PROTOCOL.md')
    shutil.copy2(HERE/'E21_ORACLE_PROTOCOL.md', root/'PROTOCOL.md')
    manifest = dict(sources={p.name: base.sha(p) for p in sources.iterdir()},
        data={p.name: base.sha(p) for p in (data/'MNIST/raw').glob('*-ubyte')},
        conditions=CONDITIONS, seeds=[0, 1, 2], steps=3000, audit_steps=AUDIT_STEPS,
        workers=3, python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), historical_training_sources_equal=True)
    assert manifest['data'] == old['data']
    base.dump(root/'manifest.json', manifest)
    cmd = [sys.executable, str(sources/'run_e21_oracle.py')]
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    subprocess.run(cmd+['preflight', '--root', str(root), '--data', str(data)], env=env, check=True)
    def job(item):
        condition, seed = item
        with (root/f'{condition}-seed{seed}.log').open('w') as log:
            args = cmd+['worker', '--root', str(root), '--data', str(data), '--condition', condition, '--seed', str(seed)]
            p = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env)
        if p.returncode:
            raise RuntimeError(f'{condition} seed{seed} failed: see log')
        return f'{condition}-seed{seed}'
    done = []
    base.dump(root/'status.json', dict(complete=False, completed=0, expected=15, preflight_passed=True))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(job, (c, s)) for c in CONDITIONS for s in range(3)]
        for f in concurrent.futures.as_completed(futures):
            done.append(f.result())
            base.dump(root/'status.json', dict(complete=False, completed=len(done), expected=15, runs=done))
            print(f'COMPLETED {len(done)}/15: {done[-1]}', flush=True)
    subprocess.run(cmd+['report', '--root', str(root), '--data', str(data)], env=env, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('run', 'preflight', 'worker', 'report'))
    p.add_argument('--root', type=Path, default=HERE/'results/e21-oracle-20260912')
    p.add_argument('--data', type=Path, default=HERE/'data')
    p.add_argument('--condition', choices=CONDITIONS, default='E21a')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.mode == 'worker':
        worker(args.root.resolve(), args.data.resolve(), args.condition, args.seed)
    else:
        globals()[args.mode](args.root.resolve(), args.data.resolve())


if __name__ == '__main__':
    main()
