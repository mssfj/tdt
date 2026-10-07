"""Isolated H2 audit: same receivers and bounded edges, oracle never trains."""
import json
from pathlib import Path
import numpy as np

from .cli import (REPO, parent, network, load_data, sample_ids, save_ids, table, write, sha)
from .model import Meter
from .proposals import Edge, targets, select_receivers, finite_pool, top_unique
from .audit import measured, delta, rank_metrics


def run(cfg, out, check):
    train, _, original, _ = load_data(cfg['device'])
    source = REPO/cfg['diagnostic_input']
    if (source/'RECONSTRUCTION.json').exists():
        from .recover import validate_reference
        reference = validate_reference(source)
        write(out/'reference_reconstruction.json', reference)
        diagnostic_digest = reference['diagnostic_summary_sha256']
    else:
        if json.loads((source/'STATUS.json').read_text())['status'] != 'complete':
            raise ValueError('Completed fixed-state diagnostic required')
        diagnostic_digest = sha(source/'summary.json')
    source_cfg = json.loads((source/'config.json').read_text())
    for key in ['seed','parent_seeds','layers','proposal_batch','chunk','m','exploration','k','penalty']:
        if cfg[key] != source_cfg[key]:
            raise ValueError(f'H2 must retain main diagnostic setting: {key}')
    rows = []
    for seed in cfg['parent_seeds']:
        cp, origin = parent(seed, cfg, out)
        assert origin['saved_sha256'] == json.loads((source/f'parent-s{seed}.json').read_text())['saved_sha256']
        net = network(cp, cfg)
        for layer in cfg['layers']:
            check()
            unit = out/f's{seed}-l{layer:02d}'
            unit.mkdir()
            ids = sample_ids(cfg['seed']+100*seed+layer, cfg)
            with np.load(source/unit.name/'data_ids.npz') as reference:
                assert np.array_equal(ids['P'], reference['P'])
            save_ids(unit, ids, original)
            x, y = train[0][ids['P']], train[1][ids['P']]
            net.meter = Meter(cfg['device'])
            with net.meter.section('shared_trace_and_receivers'):
                t = net.forward(x, trace=True)
                j, _ = targets(t['logits'], y, cfg['k'])
                receivers, _ = select_receivers(net, t, layer, j, y,
                    np.random.default_rng(cfg['seed']+seed*100+layer), cfg['m'], cfg['exploration'])
                groups = [[int(u) for u in ((net.codes[layer][v] == 0) & (t['inputs'][layer] != 0).any(0)).nonzero().flatten().tolist()] for v in receivers]
                total_active_edges = sum(map(len, groups))
                rng = np.random.default_rng(cfg['seed']+90000+seed*100+layer)
                for group in groups: rng.shuffle(group)
                pool = []
                while len(pool)//2 < cfg['pool_edges'] and any(groups):
                    for v, group in zip(receivers, groups):
                        if group and len(pool)//2 < cfg['pool_edges']:
                            u = group.pop()
                            pool.extend([Edge(layer, v, u, sign) for sign in (-1, 1)])
            shared = net.meter.report()
            write(unit/'pool_before_scores.json', dict(receivers=receivers, total_active_zero_edges=total_active_edges,
                                                      pool=[e.tuple() for e in pool]))
            net.meter = Meter(cfg['device'])
            estimates = finite_pool(net, t, layer, receivers, y, cfg['k'], cfg['penalty'], pool)
            finite_cost = net.meter.report()
            ranking = top_unique(estimates, cfg['q'], 'ce')
            write(unit/'ranking_before_oracle.json', [e.tuple() for e in ranking])
            # Independent oracle is now allowed; neither its scores nor times feed proposals.
            net.meter = Meter(cfg['device'])
            actual, injection, records = {}, {}, []
            for edge in pool:
                check()
                with net.meter.section('individual_injection_suffix'):
                    z = net.inject(t, layer, edge.v, net.scales[layer]*edge.sign*t['inputs'][layer][:, edge.u])
                    injection[edge] = delta(t['logits'], z, y)
                with net.meter.section('individual_actual_weight_forward'):
                    z = measured(net, [edge], x, cfg['chunk'])
                    actual[edge] = delta(t['logits'], z, y)
                records.append(dict(edge=edge.tuple(), estimated_ce_gain=estimates[edge]['ce'],
                                    injection_ce_gain=injection[edge]['ce_gain'], actual_ce_gain=actual[edge]['ce_gain']))
            direct_cost = net.meter.report()
            net.meter = Meter(cfg['device'])
            with net.meter.section('finite_top_q_actual_verification'):
                for edge in ranking:
                    repeated = delta(t['logits'], measured(net, [edge], x, cfg['chunk']), y)
                    assert repeated == actual[edge]
            verification_cost = net.meter.report()
            row = dict(seed=seed, layer=layer, active_zero_edges_in_selected_receivers=total_active_edges,
                audited_edges=len(pool)//2, transitions=len(pool), receiver_count=len(receivers),
                finite_suffix_calls=sum(v for key, v in finite_cost['calls'].items() if '/suffix/' in key),
                direct_suffix_calls=len(pool), costs=dict(shared=shared, finite=finite_cost, oracle=direct_cost,
                                                        finite_top_q_verification=verification_cost),
                quality=rank_metrics(pool, ranking, actual, cfg['q']))
            rows.append(row)
            table(unit/'candidates.csv', records)
            write(unit/'summary.json', row)
            print(json.dumps(dict(event='reuse_audit_complete', seed=seed, layer=layer)), flush=True)
    result = dict(status='complete', units=rows, role='development_only_timing_audit_same_initial_parents',
                  diagnostic_summary_sha256=diagnostic_digest, test_evaluations=0)
    write(out/'summary.json', result)
    return result
