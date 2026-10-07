"""Actual-weight oracle and traces. Never imported by proposal generators."""
import numpy as np
import torch
import torch.nn.functional as F
from .proposals import targets, ResponseTable


def metric(z, y):
    return dict(ce=float(F.cross_entropy(z, y, reduction='none').double().mean()),
                correct=int((z.argmax(-1) == y).sum()), n=len(y))


def delta(before, after, y):
    a, b = metric(before, y), metric(after, y)
    return dict(ce_gain=a['ce']-b['ce'], correct_gain=b['correct']-a['correct'],
                changed_predictions=int((before.argmax(-1) != after.argmax(-1)).sum()),
                max_logit_delta=float((after-before).abs().max()))


def evaluate(net, x, chunk=256, trace=False):
    if trace:
        if len(x) > chunk:
            raise ValueError('Traces must use one canonical chunk')
        return net.forward(x, trace=True)
    return torch.cat([net.forward(x[a:a+chunk]) for a in range(0, len(x), chunk)])


def measured(net, edges, x, chunk=256, trace=False):
    with net.changed([e.tuple() if hasattr(e, 'tuple') else e for e in edges]):
        return evaluate(net, x, chunk, trace)


def node_change(a, b, tolerance=1e-6, detail=False):
    d = (a-b).abs()
    changed = (a != b)
    result = dict(changed_values=int(changed.sum()), fraction=float(changed.float().mean()),
                  changed_nodes=int(changed.any(0).sum()),
                  display_changed_values=int((d > tolerance).sum()), max_abs=float(d.max()))
    if detail:
        result['node_ids'] = changed.any(0).nonzero().flatten().tolist()
    return result


def trace_change(base, actual, y, k=3, detail=False):
    k = min(k, base['logits'].shape[1])
    output = {}
    for field in ['outputs', 'inputs', 'prequant', 'a8scale', 'norms', 'relu', 'merges']:
        output[field] = [node_change(a, b, detail=detail) for a, b in zip(base[field], actual[field])]
    output['a8_codes'] = [int((a != b).sum()) for a, b in zip(base['a8'], actual['a8'])]
    output['gates'] = [dict(opened=int(((a <= 0) & (b > 0)).sum()),
                            closed=int(((a > 0) & (b <= 0)).sum()))
                       for a, b in zip(base['outputs'][1:-1:2], actual['outputs'][1:-1:2])]
    j, _ = targets(base['logits'], y, k)
    dz = actual['logits']-base['logits']
    mask = torch.zeros_like(dz, dtype=torch.bool).scatter_(1, j, True)
    dm = dz.gather(1, y[:, None])-dz.gather(1, j[:, 1:])
    output.update(target_k=k, target_abs_mean=float(dz[mask].abs().mean()),
                  outside_abs_mean=float(dz[~mask].abs().mean()) if bool((~mask).any()) else None,
                  simultaneous_margin_fraction=float((dm > 0).all(1).float().mean()),
                  margin_mean=float(dm.mean()),
                  output_exactly_unchanged=bool((dz == 0).all()),
                  internal_change_with_unchanged_output=bool((dz == 0).all() and any(r['changed_values'] for r in output['outputs'][:-1])),
                  # Numerics cannot distinguish algebraic cancellation from downstream extinction.
                  cancellation_cause='not_identified',
                  broadly_spread=bool(any(r['fraction'] > .9 for r in output['outputs'][1:])))
    if detail:
        output['logit_delta'] = dz.cpu().tolist()
    return output


def audit_edge(net, t, edge, x, y, chunk=256, detail=False, k=3):
    a = measured(net, [edge], x, chunk, trace=True)
    d = net.scales[edge.layer]*edge.sign*t['inputs'][edge.layer][:, edge.u]
    injection = net.inject(t, edge.layer, edge.v, d)
    tr = trace_change(t, a, y, k=k, detail=detail)
    record = dict(**delta(t['logits'], a['logits'], y),
        injection_bit_mismatches=int((injection != a['logits']).sum()),
        injection_prediction_mismatches=int((injection.argmax(-1) != a['logits'].argmax(-1)).sum()),
        injection_max_error=float((injection-a['logits']).abs().max()),
        relu_changes=sum(g['opened']+g['closed'] for g in tr['gates']),
        a8_changes=sum(tr['a8_codes']), changed_nodes=[r['fraction'] for r in tr['outputs']],
        receiver_closed_fraction=float((t['outputs'][edge.layer][:, edge.v] <= 0).float().mean()),
        source_nonzero_fraction=float((d != 0).float().mean()))
    if detail:
        tr['source_signal'] = t['inputs'][edge.layer][:, edge.u].cpu().tolist()
        tr['receiver_baseline'] = t['outputs'][edge.layer][:, edge.v].cpu().tolist()
        table = ResponseTable(net, t, edge.layer, edge.v)
        approximation, info = table.lookup(d)
        tr['response_lookup'] = info
        tr['approximate_logit_delta'] = approximation.cpu().tolist()
        tr['approximation_max_logit_error'] = float((approximation-(a['logits']-t['logits'])).abs().max())
    return record, tr


def rank_metrics(pool, ranking, actual, q=16):
    """Recall denominator is ONLY the provided audited transition pool."""
    ranked = ranking[:q]
    good = {e for e in pool if actual[e]['ce_gain'] > 0}
    correct_good = {e for e in pool if actual[e]['correct_gain'] > 0}
    best = max((actual[e]['ce_gain'] for e in pool), default=None)
    return dict(pool_transitions=len(pool), selected=len(ranked),
        ce_precision=sum(e in good for e in ranked)/len(ranked) if ranked else None,
        accuracy_precision=sum(e in correct_good for e in ranked)/len(ranked) if ranked else None,
        pool_ce_recall=len(set(ranked) & good)/len(good) if good else None,
        pool_accuracy_recall=len(set(ranked) & correct_good)/len(correct_good) if correct_good else None,
        pool_ce_improving=len(good), pool_accuracy_improving=len(correct_good),
        missed_best=not any(actual[e]['ce_gain'] == best for e in ranked) if best is not None else None)


def rank_correlation(a, b):
    """Spearman with average ties; no scipy dependency."""
    def ranks(x):
        x = np.asarray(x)
        return np.array([(np.count_nonzero(x < v)+(np.count_nonzero(x == v)-1)/2) for v in x])
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if len(ra)>1 and ra.std() and rb.std() else None


def select_guard(net, candidates, sx, sy, train_x, train_y, chunk=256):
    """S accuracy; stable candidate-order tie; full train strict correct-count gain."""
    if not candidates:
        return dict(accepted=False, selected=None, reason='empty'), None
    with net.meter.section('selection'):
        results = [metric(measured(net, edges, sx, chunk), sy) for edges in candidates]
    selected = max(range(len(results)), key=lambda i: results[i]['correct'])
    edges = candidates[selected]
    with net.meter.section('guard'):
        before = metric(evaluate(net, train_x, chunk), train_y)
        after = metric(measured(net, edges, train_x, chunk), train_y)
    take = bool(edges and after['correct'] > before['correct'])
    return dict(accepted=take, selected=selected, selection=results, before=before, after=after,
                rule='S_accuracy_fulltrain_strict_accuracy'), edges
