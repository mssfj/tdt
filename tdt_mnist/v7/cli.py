"""E160 CLI. Run from repository root with PYTHONPATH=tdt_mnist python -m v7.cli."""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from .model import Network, Meter, reachability
from .proposals import (Edge, targets, select_receivers, finite_pool, top_unique,
                        random_edges, small_difference, LegacySensitivity, sensitivity_pool)
from .audit import (metric, delta, evaluate, measured, audit_edge, rank_metrics,
                    rank_correlation, select_guard)
from .pairs import bounded_paths, matched_pairs, measure_pair

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
DEFAULT = dict(experiment='E160-TDT-v7', device='cuda', parent_seeds=[0, 1, 2],
    checkpoints={}, seed=1605000, layers=[1, 7, 13, 15], proposal_batch=256,
    audit_batch=1024, selection_batch=8192, chunk=256, alternate_chunk=8192,
    m=8, exploration=2, q=16, k=3, penalty=1., pool_edges=128,
    trace_limit=2, train_seconds=180, train_arms=['nested', 'nested_S2', 'nested_P2'],
    pair_cap=4, beam=64, beam_per_node=2, fanout=8, gpu_budget_seconds=3600,
    budget_file='tdt_mnist/results/v7-e160/gpu_budget.json',
    diagnostic_input='tdt_mnist/results/v7-e160/diagnostic',
    protocol='doc/tdt-v7/E160_PROTOCOL.md')


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def configure():
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    # Same setting as experiment_v59.setup; no TF32 or autocast.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
        torch.backends.cudnn.conv.fp32_precision = 'ieee'


def load_data(device):
    from torchvision.datasets import MNIST
    ds = MNIST(HERE/'data', train=True, download=False)
    ids = torch.randperm(60000, generator=torch.Generator().manual_seed(5900))
    train_ids, val_ids = ids[5000:55000], ids[:5000]

    def prepare(ix):
        x = F.adaptive_avg_pool2d(ds.data[ix].float().unsqueeze(1)/255, (9, 10))
        return ((x-.1307)/.3081).flatten(1).to(device), ds.targets[ix].to(device)
    return prepare(train_ids), prepare(val_ids), train_ids, val_ids


def parent(seed, cfg, out):
    from experiment_v59 import initial, SHAPES, OFF
    specification = cfg['checkpoints'].get(str(seed))
    if specification:
        path = Path(specification['path'])
        if sha(path) != specification['sha256']:
            raise ValueError('Parent SHA256 differs from preregistered hash')
        cp = torch.load(path, map_location='cpu', weights_only=False)
        origin = dict(path=str(path), sha256=sha(path), stage=specification['stage'])
    else:
        c, s = initial(seed)
        cp = dict(codes=c, scales=s, step=0, config=dict(seed=seed),
                  evidence=[dict(first=torch.zeros(int(OFF[l+1]-OFF[l])),
                                 second=torch.zeros(int(OFF[l+1]-OFF[l])), t=0) for l in range(16)])
        origin = dict(function='experiment_v59.initial', seed=seed, stage='initial',
                      source_sha256=sha(HERE/'experiment_v59.py'))
    assert cp['codes'].shape == (int(OFF[-1]),) and cp['codes'].dtype == torch.int8
    assert cp['scales'].shape == (16,) and cp['scales'].dtype == torch.float32
    assert torch.equal(cp['scales'], initial(seed)[1]), 'Fixed scales required'
    assert bool((cp['codes'].abs() <= 1).all())
    if 'evidence' not in cp:
        raise ValueError('Historical comparison requires parent evidence; do not silently reset')
    destination = out/f'parent-s{seed}.pt'
    torch.save(cp, destination)
    origin['saved_sha256'] = sha(destination)
    write(out/f'parent-s{seed}.json', origin)
    return cp, origin


def network(cp, cfg):
    from experiment_v59 import OFF, SHAPES
    c = [cp['codes'][OFF[l]:OFF[l+1]].view(s).to(cfg['device']) for l, s in enumerate(SHAPES)]
    return Network(c, cp['scales'].to(cfg['device']), Meter(cfg['device']))


def sample_ids(seed, cfg, n=50000):
    rng = np.random.default_rng(seed)
    p, a, s = cfg['proposal_batch'], cfg['audit_batch'], cfg['selection_batch']
    if p+a+s > n:
        raise ValueError('P, A, S must be disjoint train subsets')
    ix = rng.choice(n, p+a+s, replace=False)
    return dict(P=ix[:p], A=ix[p:p+a], S=ix[p+a:])


def freeze_pool(net, layer, rng, limit):
    # Round-robin receiver strata, sampled before any method scores.
    by_receiver = []
    for v in rng.permutation(net.codes[layer].shape[0]):
        us = (net.codes[layer][v] == 0).nonzero().flatten().cpu().numpy()
        by_receiver.append([(layer, int(v), int(u)) for u in rng.permutation(us)])
    edges = []
    while len(edges) < limit and any(by_receiver):
        for group in by_receiver:
            if group and len(edges) < limit:
                edges.append(group.pop())
    return [Edge(l, v, u, s) for l, v, u in edges for s in (-1, 1)]


def save_ids(out, ids, original_ids):
    np.savez_compressed(out/'data_ids.npz', **ids,
                        **{key+'_mnist': original_ids[value].numpy() for key, value in ids.items()})
    write(out/'data_ids.json', {key: value.tolist() for key, value in ids.items()})


def smoke(cfg, out, check):
    cp, origin = parent(cfg['parent_seeds'][0], cfg, out)
    net = network(cp, cfg)
    data, _, original, _ = load_data(cfg['device'])
    ids = sample_ids(cfg['seed'], cfg)
    save_ids(out, ids, original)
    x, y = data[0][ids['P']], data[1][ids['P']]
    from forward_coordinate_engine_v2 import model_forward, model_trace
    from experiment_v60 import suffix
    t = net.forward(x, trace=True)
    ref = model_trace(x, net._mats)
    assert torch.equal(t['logits'], model_forward(x, net._mats))
    assert all(torch.equal(a, b) for a, b in zip(t['inputs'], ref['inputs']))
    rows = []
    for l in range(len(net.codes)):
        check()
        assert torch.equal(net.suffix(t['outputs'][l], l, t), t['logits'])
        assert torch.equal(net.suffix(t['outputs'][l], l, t), suffix(t['outputs'][l], l, ref, net._mats))
        edges = random_edges(net, t, l, np.random.default_rng(cfg['seed']+l), 2)
        for edge in edges:
            with net.meter.section('smoke_audit'):
                row, _ = audit_edge(net, t, edge, x, y, cfg['chunk'], k=cfg['k'])
            rows.append(dict(edge=edge.tuple(), **row))
    if cfg['device'].startswith('cuda'):
        with net.meter.section('legacy_graph_setup'):
            engine = LegacySensitivity(net, cfg['layers'][0], len(x), cp['evidence'][cfg['layers'][0]])
        _, q, _ = engine.measure(x, y)
        assert torch.isfinite(q).all()
    table(out/'candidates.csv', rows)
    result = dict(status='complete', parent=origin, canonical_forward_bit_equal=True,
                  unchanged_suffix_bit_equal_all_layers=True, candidates=len(rows),
                  injection_prediction_mismatches=sum(r['injection_prediction_mismatches'] for r in rows),
                  injection_max_error=max(r['injection_max_error'] for r in rows), meter=net.meter.report())
    write(out/'summary.json', result)
    return result


def diagnostic(cfg, out, check):
    train, validation, original, _ = load_data(cfg['device'])
    tx, ty = train
    units = []
    for seed in cfg['parent_seeds']:
        cp, origin = parent(seed, cfg, out)
        net = network(cp, cfg)
        for layer in cfg['layers']:
            check()
            unit = out/f's{seed}-l{layer:02d}'
            unit.mkdir()
            ids = sample_ids(cfg['seed']+100*seed+layer, cfg)
            save_ids(unit, ids, original)
            # This pool and its order are frozen before seeing any score or oracle.
            pool = freeze_pool(net, layer, np.random.default_rng(cfg['seed']+10000+100*seed+layer), cfg['pool_edges'])
            write(unit/'audit_pool.json', [e.tuple() for e in pool])
            x, y = tx[ids['P']], ty[ids['P']]
            ax, ay = tx[ids['A']], ty[ids['A']]
            net.meter = Meter(cfg['device'])
            with net.meter.section('proposal_trace'):
                t = net.forward(x, trace=True)
                j, _ = targets(t['logits'], y, cfg['k'])
            with net.meter.section('receiver_selection'):
                receivers, info_r = select_receivers(net, t, layer, j, y, np.random.default_rng(cfg['seed']+seed*100+layer), cfg['m'], cfg['exploration'])
                preferred, info_p = select_receivers(net, t, layer, j, y, np.random.default_rng(cfg['seed']+seed*100+layer), cfg['m'], cfg['exploration'], True)
            shared_cost = net.meter.report()
            net.meter = Meter(cfg['device'])
            # F and O share this table. P gets the same scores/points, only receiver rule differs.
            fo = finite_pool(net, t, layer, receivers, y, cfg['k'], cfg['penalty'])
            fo_cost = net.meter.report()
            net.meter = Meter(cfg['device'])
            preferred_values = finite_pool(net, t, layer, preferred, y, cfg['k'], cfg['penalty'])
            p_cost = net.meter.report()
            net.meter = Meter(cfg['device'])
            g = q = None
            svalues = {}
            if cfg['device'].startswith('cuda'):
                with net.meter.section('legacy_graph_setup'):
                    legacy = LegacySensitivity(net, layer, len(x), cp['evidence'][layer])
                g, q, _ = legacy.measure(x, y)
                with net.meter.section('legacy_edge_scoring'):
                    svalues = sensitivity_pool(net, layer, q, g)
                del legacy
            s_cost = net.meter.report()
            net.meter = Meter(cfg['device'])
            with net.meter.section('random_generation'):
                random = random_edges(net, t, layer, np.random.default_rng(cfg['seed']+20000+seed*100+layer), cfg['q'])
            r_cost = net.meter.report()
            generated = dict(R=random, F=top_unique(fo, cfg['q'], 'ce'),
                             O=top_unique(fo, cfg['q'], 'margin'), P=top_unique(preferred_values, cfg['q'], 'margin'))
            if svalues:
                active_s = {e: s for e, s in svalues.items() if bool((t['inputs'][layer][:, e.u] != 0).any())}
                generated['S'] = top_unique(active_s, cfg['q'], 'rms')
            write(unit/'generated_before_audit.json', {m: [e.tuple() for e in es] for m, es in generated.items()})
            # Common pool responses are a separate diagnostic expense, never search savings.
            net.meter = Meter(cfg['device'])
            common = finite_pool(net, t, layer, sorted({e.v for e in pool}), y, cfg['k'], cfg['penalty'], pool)
            small = small_difference(net, t, layer, sorted({e.v for e in pool}), y)
            common_order = dict(F=top_unique(common, cfg['q'], 'ce'), O=top_unique(common, cfg['q'], 'margin'),
                                small=top_unique({e: small[e] for e in pool}, cfg['q'], 'small'))
            # P equals O when receivers are fixed: explicitly report, do not claim a new score.
            common_order['P'] = common_order['O'].copy()
            rr = np.random.default_rng(cfg['seed']+30000+seed*100+layer)
            common_order['R'] = top_unique({e: dict(random=float(rr.random())) for e in pool}, cfg['q'], 'random')
            if svalues:
                common_order['S'] = top_unique({e: svalues[e] for e in pool}, cfg['q'], 'rms')
                common_order['raw'] = top_unique({e: svalues[e] for e in pool}, cfg['q'], 'raw')
            write(unit/'ranking_before_audit.json', {m: [e.tuple() for e in es] for m, es in common_order.items()})
            common_cost = net.meter.report()
            # Freeze S selection before the separate A oracle. Full-train guard
            # includes A examples by design and is not an independent holdout.
            net.meter = Meter(cfg['device'])
            selected, selected_edges = {}, {}
            for method, edges in generated.items():
                check()
                decision, chosen = select_guard(net, [[e] for e in edges], tx[ids['S']], ty[ids['S']], tx, ty, cfg['chunk'])
                selected[method], selected_edges[method] = decision, chosen
            write(unit/'selected_before_audit.json', selected)
            # All P/S choices are now fixed. Oracle values stay in this module.
            with net.meter.section('audit_base'):
                az = evaluate(net, ax, cfg['chunk'])
            actual_p, actual_a, candidate_rows, traces = {}, {}, [], []
            union = sorted(set(pool).union(*(set(es) for es in generated.values())))
            for i, edge in enumerate(union):
                check()
                detail = i < cfg['trace_limit']
                with net.meter.section('audit_oracle_P'):
                    ap, tr = audit_edge(net, t, edge, x, y, cfg['chunk'], detail, k=cfg['k'])
                with net.meter.section('audit_oracle_A'):
                    aa = delta(az, measured(net, [edge], ax, cfg['chunk']), ay)
                actual_p[edge], actual_a[edge] = ap, aa
                estimate = common.get(edge) or fo.get(edge) or preferred_values.get(edge)
                row = dict(layer=edge.layer, v=edge.v, u=edge.u, sign=edge.sign,
                           in_common_pool=edge in common, proposed_by=[m for m, es in generated.items() if edge in es],
                           **{'P_'+k: v for k, v in ap.items()}, **{'A_'+k: v for k, v in aa.items()})
                if estimate:
                    row.update({'estimate_'+k: v for k, v in estimate.items()})
                    row['estimate_ce_error'] = estimate['ce']-ap['ce_gain']
                    row['estimate_sign_error'] = bool((estimate['ce'] > 0) != (ap['ce_gain'] > 0))
                if edge in small:
                    row['small_score'] = small[edge]['small']
                if edge in svalues:
                    row.update({'legacy_'+k: v for k, v in svalues[edge].items()})
                candidate_rows.append(row)
                if detail:
                    traces.append(dict(edge=edge.tuple(), **tr))
            table(unit/'candidates.csv', candidate_rows)
            write(unit/'traces.json', traces)
            quality = {role: {m: rank_metrics(pool, es, values, cfg['q']) for m, es in common_order.items()}
                       for role, values in [('P', actual_p), ('A', actual_a)]}
            generation = {m: {role: dict(ce_improvement_rate=float(np.mean([v[e]['ce_gain'] > 0 for e in es])),
                                                accuracy_improvement_rate=float(np.mean([v[e]['correct_gain'] > 0 for e in es])))
                                  for role, v in [('P', actual_p), ('A', actual_a)]} for m, es in generated.items() if es}
            small_abs = [abs(small[e]['small']) for e in pool]
            threshold = float(np.median(small_abs))
            low = [e for e in pool if abs(small[e]['small']) <= threshold]
            correlations = {m: rank_correlation([common[e][m] for e in pool], [actual_p[e]['ce_gain'] for e in pool]) for m in ['ce', 'margin']}
            for method, edges in generated.items():
                check()
                decision, chosen = selected[method], selected_edges[method]
                if chosen:
                    edge = chosen[0]
                    with net.meter.section('audit_selected_validation_and_shape'):
                        vb = evaluate(net, validation[0], cfg['chunk'])
                        va = measured(net, chosen, validation[0], cfg['chunk'])
                        alternate = measured(net, chosen, x, cfg['alternate_chunk'])
                        primary = measured(net, chosen, x, cfg['chunk'])
                        # Full train alternate shape, necessary to audit guard robustness.
                        alt_b = metric(evaluate(net, tx, cfg['alternate_chunk']), ty)
                        alt_a = metric(measured(net, chosen, tx, cfg['alternate_chunk']), ty)
                    decision.update(edge=edge.tuple(), P=actual_p[edge], A=actual_a[edge],
                        validation=delta(vb, va, validation[1]), alternate_train_correct_gain=alt_a['correct']-alt_b['correct'],
                        P_alternate_prediction_mismatches=int((alternate.argmax(-1) != primary.argmax(-1)).sum()))
                selected[method] = decision
            row = dict(seed=seed, layer=layer, parent=origin, commonality=info_p, random_receivers=info_r,
                generation=generation, ranking=quality, correlations=correlations,
                low_small_sensitivity=dict(pool_count=len(low), threshold=threshold,
                    ce_improving=sum(actual_p[e]['ce_gain'] > 0 for e in low),
                    accuracy_improving=sum(actual_p[e]['correct_gain'] > 0 for e in low)),
                injection_prediction_mismatches=sum(v['injection_prediction_mismatches'] for v in actual_p.values()),
                approximation_ce_mae=float(np.mean([abs(common[e]['ce']-actual_p[e]['ce_gain']) for e in pool])),
                approximation_sign_errors=sum((common[e]['ce'] > 0) != (actual_p[e]['ce_gain'] > 0) for e in pool),
                boundary_strata={label: dict(n=len(es), ce_improving=sum(actual_p[e]['ce_gain'] > 0 for e in es),
                    correct_improving=sum(actual_p[e]['correct_gain'] > 0 for e in es)) for label, es in {
                        'relu_changed': [e for e in pool if actual_p[e]['relu_changes'] > 0],
                        'relu_unchanged': [e for e in pool if actual_p[e]['relu_changes'] == 0],
                        'a8_changed': [e for e in pool if actual_p[e]['a8_changes'] > 0],
                        'a8_unchanged': [e for e in pool if actual_p[e]['a8_changes'] == 0]}.items()},
                selected=selected, costs=dict(shared_trace_and_receiver_selection=shared_cost,
                    F_O_shared=fo_cost, P=p_cost, S=s_cost, R=r_cost,
                    common_pool_diagnostic=common_cost, oracle_selection_guard=net.meter.report()))
            write(unit/'summary.json', row)
            units.append(row)
            print(json.dumps(dict(event='diagnostic_unit_complete', seed=seed, layer=layer,
                                  saturated=info_p['saturated']), ensure_ascii=False), flush=True)
    result = dict(status='complete', units=units, test_evaluations=0)
    write(out/'summary.json', result)
    return result


def extra_candidates(nested, ranked, count=2):
    seen = {tuple(sorted(e.tuple() for e in es)) for es in nested}
    result = []
    seen_edges = {(es[0].layer, es[0].v, es[0].u) for es in nested if len(es) == 1}
    for edge in ranked:
        key = (edge.layer, edge.v, edge.u)
        signature = (edge.tuple(),)
        if signature not in seen and key not in seen_edges:
            result.append([edge])
            seen.add(signature)
            seen_edges.add(key)
        if len(result) == count:
            break
    return result


def training(cfg, out, check):
    if not cfg['device'].startswith('cuda'):
        raise ValueError('Unmodified legacy nested comparison requires CUDA')
    train, validation, original, _ = load_data(cfg['device'])
    tx, ty = train
    runs = []
    for seed in cfg['parent_seeds']:
        cp, origin = parent(seed, cfg, out)
        arms = cfg['train_arms']
        shift = seed % len(arms)
        for arm in arms[shift:]+arms[:shift]:
            check()
            run = out/f's{seed}-{arm}'
            run.mkdir()
            started = time.perf_counter()
            net = network(cp, cfg)
            torch.cuda.reset_peak_memory_stats()
            # All method-specific construction, warmup and initial evaluation are charged.
            with net.meter.section('legacy_graph_setup'):
                graph_pool = torch.cuda.graph_pool_handle()
                engines = [LegacySensitivity(net, l, cfg['proposal_batch'], cp['evidence'][l], graph_pool) for l in range(16)]
            with net.meter.section('initial_validation'):
                initial_metric = metric(evaluate(net, validation[0], cfg['chunk']), validation[1])
            rng = np.random.default_rng(cfg['seed']+seed*100)
            proposal_rng = np.random.default_rng(cfg['seed']+50000+seed*100)
            steps, accepted, openings, closings = 0, 0, 0, 0
            events = []
            fixed_steps = {}
            initial_nonzero = sum(int((c != 0).sum()) for c in net.codes)
            while time.perf_counter()-started < cfg['train_seconds']:
                check()
                l = steps % 16
                ids = sample_ids(int(rng.integers(2**31)), cfg)
                x, y = tx[ids['P']], ty[ids['P']]
                _, q, targets_nested = engines[l].measure(x, y)
                candidates = []
                # Keep exactly the six legacy targets (including any identical/no-op targets).
                for target in targets_nested[1:]:
                    diff = target.reshape(net.codes[l].shape).short()-net.codes[l].short()
                    candidates.append([Edge(l, v, u, int(diff[v, u])) for v, u in (diff != 0).nonzero().tolist()])
                if arm != 'nested':
                    with net.meter.section('additional_proposal_trace'):
                        t = net.forward(x, trace=True)
                    if arm == 'nested_S2':
                        with net.meter.section('additional_S_scoring'):
                            values = sensitivity_pool(net, l, q)
                            values = {e: v for e, v in values.items() if bool((t['inputs'][l][:, e.u] != 0).any())}
                            ranked = top_unique(values, len(values), 'rms')
                    elif arm == 'nested_P2':
                        with net.meter.section('receiver_selection'):
                            j, _ = targets(t['logits'], y, cfg['k'])
                            receivers, _ = select_receivers(net, t, l, j, y, proposal_rng, cfg['m'], cfg['exploration'], True)
                        values = finite_pool(net, t, l, receivers, y, cfg['k'], cfg['penalty'])
                        ranked = top_unique(values, len(values), 'margin')
                    else:
                        raise ValueError(arm)
                    extras = extra_candidates(candidates, ranked)
                    if len(extras) != 2:
                        raise RuntimeError('Matched two-candidate budget unavailable; do not silently change arms')
                    candidates += extras
                decision, chosen = select_guard(net, candidates, tx[ids['S']], ty[ids['S']], tx, ty, cfg['chunk'])
                if decision['accepted']:
                    for e in chosen:
                        openings += int(net.codes[e.layer][e.v, e.u] == 0)
                        closings += int(int(net.codes[e.layer][e.v, e.u])+e.sign == 0)
                    net.commit([e.tuple() for e in chosen])
                    accepted += 1
                steps += 1
                event = dict(step=steps, layer=l, candidates=[[e.tuple() for e in es] for es in candidates],
                             **decision, elapsed=time.perf_counter()-started)
                with net.meter.section('save_attempt'):
                    np.savez_compressed(run/f'ids-{steps:05d}.npz', **ids)
                    with (run/'steps.jsonl').open('a') as f:
                        f.write(json.dumps(event)+'\n')
                    # Durable restart state, including ALL evidence and RNGs, after every attempt.
                    torch.save(dict(codes=torch.cat([c.cpu().flatten() for c in net.codes]),
                        scales=net.scales.cpu(), evidence=[e.engine.state_dict() for e in engines],
                        step=steps, data_rng=rng.bit_generator.state, proposal_rng=proposal_rng.bit_generator.state,
                        config=cfg, arm=arm, seconds=time.perf_counter()-started), run/'latest.pt.tmp')
                    (run/'latest.pt.tmp').replace(run/'latest.pt')
                if steps in [16, 32, 96, 192]:
                    with net.meter.section('fixed_attempt_validation'):
                        fixed_steps[str(steps)] = dict(seconds=time.perf_counter()-started,
                            validation=metric(evaluate(net, validation[0], cfg['chunk']), validation[1]))
                events.append(event)
                print(json.dumps(dict(event='train_attempt', seed=seed, arm=arm, step=steps,
                                      accepted=accepted, seconds=time.perf_counter()-started)), flush=True)
            with net.meter.section('terminal_evaluation'):
                final = metric(evaluate(net, validation[0], cfg['chunk']), validation[1])
                alternate = metric(evaluate(net, validation[0], cfg['alternate_chunk']), validation[1])
                final_train = metric(evaluate(net, tx, cfg['chunk']), ty)
            elapsed = time.perf_counter()-started
            row = dict(seed=seed, arm=arm, parent=origin, status='complete' if steps else 'incomplete_no_attempt',
                seconds=elapsed, time_limit=cfg['train_seconds'], overshoot_seconds=max(0., elapsed-cfg['train_seconds']),
                initial_validation=initial_metric, final_validation=final, alternate_validation=alternate,
                final_train=final_train, attempts=steps, accepted=accepted, openings=openings, closings=closings,
                initial_nonzero=initial_nonzero, final_nonzero=sum(int((c != 0).sum()) for c in net.codes),
                measured_candidates=sum(len(e['candidates']) for e in events),
                fixed_steps=fixed_steps,
                seconds_per_measured_candidate=elapsed/sum(len(e['candidates']) for e in events) if events else None,
                max_vram_bytes=torch.cuda.max_memory_allocated(), meter=net.meter.report(),
                seconds_per_accept=elapsed/accepted if accepted else None)
            write(run/'summary.json', row)
            runs.append(row)
            del engines
            torch.cuda.empty_cache()
    result = dict(status='complete' if all(r['status']=='complete' for r in runs) else 'incomplete', runs=runs, test_evaluations=0)
    write(out/'summary.json', result)
    return result


def pair_diagnostic(cfg, out, check):
    train, _, original, _ = load_data(cfg['device'])
    all_rows = []
    for seed in cfg['parent_seeds']:
        check()
        cp, _ = parent(seed, cfg, out)
        net = network(cp, cfg)
        ids = sample_ids(cfg['seed']+seed*100, cfg)
        unit = out/f's{seed}'
        unit.mkdir()
        save_ids(unit, ids, original)
        x, y = train[0][ids['P']], train[1][ids['P']]
        rng = np.random.default_rng(cfg['seed']+seed)
        with net.meter.section('bounded_path_search'):
            paths = bounded_paths(net, rng, cfg['beam'], cfg['beam_per_node'], cfg['pair_cap'], cfg['fanout'])
        sensitivity = {}
        if cfg['device'].startswith('cuda'):
            for l in sorted({e[0] for pair in paths for e in pair}):
                check()
                with net.meter.section('legacy_graph_setup'):
                    engine = LegacySensitivity(net, l, len(x), cp['evidence'][l])
                _, sensitivity[l], _ = engine.measure(x, y)
                del engine
        matched = matched_pairs(net, paths, rng, sensitivity or None)
        write(unit/'pairs_before_audit.json', matched)
        rows = []
        for arm, pairs in matched.items():
            for i, pair in enumerate(pairs):
                check()
                with net.meter.section('pair_oracle'):
                    values = measure_pair(net, pair, x, y, cfg['chunk'])
                rows.extend(dict(seed=seed, arm=arm, pair=i, **row) for row in values)
        table(unit/'pairs.csv', rows)
        write(unit/'summary.json', dict(status='complete', rows=rows, meter=net.meter.report(),
                                        pairs_found=len(paths), search_caps={k: cfg[k] for k in ['beam','beam_per_node','pair_cap','fanout']}))
        all_rows.extend(rows)
    result = dict(status='complete', rows=all_rows, training=False, test_evaluations=0)
    write(out/'summary.json', result)
    return result


def aggregate(inputs, out):
    records = []
    for path in inputs:
        root = Path(path)
        status = json.loads((root/'STATUS.json').read_text())
        if status['status'] != 'complete':
            raise ValueError(f'Incomplete/failed run cannot be aggregated as success: {root}')
        value = json.loads((root/'summary.json').read_text())
        records.append(dict(path=str(root), sha256=sha(root/'summary.json'), summary=value))
    # Parent unit weighting, not candidate/sample count weighting.
    by_parent = {}
    for record in records:
        for u in record['summary'].get('units', []):
            if 'generation' not in u:
                continue
            p = by_parent.setdefault(str(u['seed']), {})
            for m, roles in u['generation'].items():
                p.setdefault(m, []).append(roles['A']['ce_improvement_rate'])
    means = {p: {m: float(np.mean(values)) for m, values in groups.items()} for p, groups in by_parent.items()}
    equal = {m: float(np.mean([p[m] for p in means.values() if m in p])) for m in sorted({m for p in means.values() for m in p})}
    paired = []
    for record in records:
        runs = record['summary'].get('runs', [])
        for seed in sorted({r['seed'] for r in runs}):
            rr = {r['arm']: r for r in runs if r['seed']==seed}
            if {'nested_S2','nested_P2'} <= rr.keys():
                paired.append(dict(seed=seed, P2_minus_S2_accuracy_pp=100*(rr['nested_P2']['final_validation']['correct']-
                    rr['nested_S2']['final_validation']['correct'])/rr['nested_S2']['final_validation']['n']))
    value = dict(status='complete', inputs=records, parent_means_A_ce_improvement_rate=means,
                 equal_parent_mean_A_ce_improvement_rate=equal, paired_training=paired,
                 independent_parent_count=len(means), confidence_interval=None,
                 interval_note='Few initial parents; no established superiority claim.')
    write(out, value)
    return value


def snapshot(out, cfg):
    dest = out/'sources'
    dest.mkdir()
    todo = list((HERE/'v7').glob('*.py'))
    seen = set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        target = dest/p.relative_to(HERE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        for node in ast.walk(ast.parse(p.read_text())):
            names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            for name in names:
                candidate = HERE/((name or '').split('.')[0]+'.py')
                if candidate.is_file():
                    todo.append(candidate)
    protocol = REPO/cfg['protocol']
    shutil.copy2(protocol, dest/protocol.name)
    write(out/'source_hashes.json', {str(p.relative_to(dest)): sha(p) for p in dest.rglob('*') if p.is_file()})
    diff = subprocess.run(['git', 'diff', '--binary', 'HEAD'], cwd=REPO, capture_output=True, check=True).stdout
    # Include new source/config files: plain git diff HEAD omits untracked work.
    for path in sorted(set(seen) | set((HERE/'v7/configs').glob('*.json')) | {protocol}):
        rel = str(path.relative_to(REPO))
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', rel], cwd=REPO, capture_output=True)
        if tracked.returncode:
            part = subprocess.run(['git', 'diff', '--no-index', '--', '/dev/null', rel], cwd=REPO, capture_output=True)
            if part.returncode not in [0, 1]:
                raise RuntimeError(part.stderr.decode())
            diff += part.stdout
    (out/'code.diff').write_bytes(diff)
    write(out/'git.json', dict(commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO).decode().strip(),
                              status=subprocess.check_output(['git','status','--short'], cwd=REPO).decode(),
                              diff_sha256=sha(out/'code.diff'), untracked_sources='included in code.diff and sources/'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['smoke', 'diagnose', 'train', 'pairs', 'reuse', 'aggregate'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--inputs', nargs='*', default=[])
    args = parser.parse_args()
    if args.command == 'aggregate':
        aggregate(args.inputs, args.out)
        return
    cfg = DEFAULT.copy()
    if args.config:
        overrides = json.loads(args.config.read_text())
        unknown = set(overrides)-set(cfg)
        if unknown:
            raise ValueError(f'Unknown configuration keys: {unknown}')
        cfg.update(overrides)
    if cfg['proposal_batch'] > cfg['chunk']:
        raise ValueError('Phase0/1 P must fit one canonical chunk; multi-chunk injection not implemented')
    if cfg['pool_edges'] > 128:
        raise ValueError('Initial oracle pool capped at 128 zero edges')
    for key in ['proposal_batch', 'audit_batch', 'selection_batch', 'chunk', 'alternate_chunk',
                'm', 'q', 'pool_edges', 'beam', 'beam_per_node', 'pair_cap', 'fanout']:
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if not 0 <= cfg['exploration'] <= cfg['m'] or cfg['k'] not in [2, 3]:
        raise ValueError('Unsupported receiver/target settings')
    if cfg['penalty'] not in [0., 1.] or (args.command == 'train' and cfg['penalty'] != 1.):
        raise ValueError('lambda=0 is restricted to fixed-state auxiliary comparisons')
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'config.json', dict(command=args.command, **cfg))
    write(args.out/'STATUS.json', dict(status='running', pid=os.getpid(), command=args.command))
    logfile = (args.out/'run.log').open('w')
    class Tee:
        def __init__(self, stream): self.stream = stream
        def write(self, s): self.stream.write(s); logfile.write(s); logfile.flush()
        def flush(self): self.stream.flush(); logfile.flush()
    sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)
    started = time.perf_counter()
    gpu = cfg['device'].startswith('cuda')
    budget_path = REPO/cfg['budget_file']
    lock = budget_path.with_suffix('.lock')
    acquired = False
    budget = dict(charged_seconds=0., runs=[])
    final_status = 'failed'
    try:
        if gpu:
            budget_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            acquired = True
            if budget_path.exists(): budget = json.loads(budget_path.read_text())
        remaining = cfg['gpu_budget_seconds']-budget['charged_seconds'] if gpu else float('inf')
        def check():
            if time.perf_counter()-started >= remaining:
                raise TimeoutError('Shared GPU wall-time budget reached; no automatic retry')
        check()
        configure()
        snapshot(args.out, cfg)
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        write(args.out/'environment.json', dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
            platform=platform.platform(), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if gpu else None,
            restoration_bytes=0, gpu_seconds_remaining=remaining if gpu else None,
            max_vram_available_bytes=torch.cuda.get_device_properties(0).total_memory if gpu else None,
            max_vram_allocated_before=torch.cuda.max_memory_allocated() if gpu else 0,
            threads=torch.get_num_threads(), numerical='FP32 IEEE, deterministic, no autocast',
            train_data_sha256={p.name: sha(p) for p in (HERE/'data/MNIST/raw').glob('train-*-ubyte')}))
        if args.command == 'reuse':
            from .reuse import run
            result = run(cfg, args.out, check)
        else:
            result = dict(smoke=smoke, diagnose=diagnostic, train=training, pairs=pair_diagnostic)[args.command](cfg, args.out, check)
        final_status = result['status']
    except BaseException:
        (args.out/'failure.txt').write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        seconds = time.perf_counter()-started
        if gpu and acquired:
            budget['charged_seconds'] += seconds
            budget['runs'].append(dict(out=str(args.out), seconds=seconds, status=final_status))
            write(budget_path, budget)
            lock.unlink()
        write(args.out/'STATUS.json', dict(status=final_status, seconds=seconds,
            max_vram_bytes=torch.cuda.max_memory_allocated() if gpu and torch.cuda.is_initialized() else 0,
            gpu_time_definition='entire command wall time, includes setup/data/I/O/audits',
            test_evaluations=0))
        print(json.dumps(dict(event='finished', status=final_status, seconds=seconds)), flush=True)


if __name__ == '__main__':
    main()
