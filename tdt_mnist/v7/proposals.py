"""Proposal-only API: receives P, never audit/validation labels or oracle values."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from .model import reachability


@dataclass(frozen=True, order=True)
class Edge:
    layer: int
    v: int
    u: int
    sign: int

    def tuple(self):
        return (self.layer, self.v, self.u, self.sign)


def targets(z, y, k=3):
    if not 2 <= k <= z.shape[1]:
        raise ValueError('k must include true class and at least one wrong class')
    p = z.softmax(-1)
    wrong = p.clone()
    wrong.scatter_(1, y[:, None], -1)
    # Stable descending probability; lower class index wins ties.
    j = torch.argsort(wrong, dim=1, descending=True, stable=True)[:, :k-1]
    return torch.cat([y[:, None], j], 1), p


def scores(z, dz, y, j, p, penalty=1.):
    # z is [B,C], dz is [B,C]; never choose signs per example.
    delta_ce = torch.logsumexp(z+dz, -1)-torch.logsumexp(z, -1)-dz.gather(1, y[:, None])[:, 0]
    dm = dz.gather(1, y[:, None])-dz.gather(1, j[:, 1:])
    margin = (p.gather(1, j[:, 1:])*(dm-penalty*(-dm).clamp_min(0))).sum(-1)
    return dict(ce=float(-delta_ce.mean()), margin=float(margin.mean()),
                simultaneous=float((dm > 0).all(-1).float().mean()))


def commonality(reach, j, y):
    r = reach.to(j.device)
    c = (r[:, y].float() * r[:, j].float().mean(-1)).mean(-1)
    outside = (r.sum(-1)[:, None] - r[:, j].sum(-1)).float().mean(-1)
    return c.cpu().numpy(), outside.cpu().numpy()


def eligible(net, t, layer):
    active_inputs = (t['inputs'][layer] != 0).any(0)
    # Inactive RECEIVERS remain eligible. Sources are excluded only for this P.
    return ((net.codes[layer] == 0) & active_inputs[None, :]).any(1).nonzero().flatten().cpu().numpy()


def select_receivers(net, t, layer, j, y, rng, m=8, exploration=2, priority=False):
    pool = eligible(net, t, layer)
    c, outside = commonality(reachability(net)[layer], j, y)
    shuffled = rng.permutation(pool)
    size = min(m, len(pool))
    if priority:
        order = sorted(shuffled.tolist(), key=lambda v: -c[v])
        top = order[:max(0, size-min(exploration, size))]
        rest = [int(v) for v in shuffled if v not in top]
        chosen = top + rest[:size-len(top)]
    else:
        chosen = shuffled[:size].tolist()
    return chosen, dict(eligible=len(pool), selected=len(chosen),
        unique_commonality=len(np.unique(c[pool])), saturated=bool(len(pool) and np.ptp(c[pool]) == 0),
        commonality=c.tolist(), outside=outside.tolist(), receiver_fraction=size/max(1, len(pool)))


class ResponseTable:
    """At most 8 nonzero per-example injections; exact suffix, approximate lookup."""
    def __init__(self, net, t, layer, receiver):
        self.net, self.t, self.layer, self.v = net, t, layer, receiver
        self.version = net.version
        inputs = t['inputs'][layer]
        zeros = (net.codes[layer][receiver] == 0).nonzero().flatten()
        values = (inputs[:, zeros]*net.scales[layer]).abs()
        if not len(zeros):
            raise ValueError('Receiver has no zero edge')
        qs = torch.quantile(values, torch.tensor([.25, .5, .75, 1.], device=values.device), dim=1).T
        # Deduplicate each example separately; 0 is stored from the base trace.
        unique = [np.unique(row[row > 0]) for row in qs.cpu().numpy()]
        max_points = max(map(len, unique), default=0)
        knots = torch.zeros((len(inputs), 1+2*max_points), device=inputs.device)
        valid = torch.zeros_like(knots, dtype=torch.bool)
        valid[:, 0] = True
        for n, row in enumerate(unique):
            for k, val in enumerate(row):
                knots[n, 1+2*k] = -float(val)
                knots[n, 2+2*k] = float(val)
                valid[n, 1+2*k:3+2*k] = True
        self.knots, self.valid = knots, valid
        self.responses = torch.zeros((*knots.shape, t['logits'].shape[1]), device=inputs.device)
        self.calls = 0
        with net.meter.section('response_measurement'):
            for k in range(1, knots.shape[1]):
                self.responses[:, k] = net.inject(t, layer, receiver, knots[:, k])-t['logits']
                self.calls += 1

    def lookup(self, d):
        if self.version != self.net.version:
            raise RuntimeError('Stale response table')
        distance = (self.knots-d[:, None]).abs().masked_fill(~self.valid, torch.inf)
        ix = distance.argmin(1)
        rows = torch.arange(len(d), device=d.device)
        dz = self.responses[rows, ix]
        # Bracketing response discontinuity is diagnostic, not an error bound.
        lower = self.knots.masked_fill(~self.valid | (self.knots > d[:, None]), -torch.inf).argmax(1)
        upper = self.knots.masked_fill(~self.valid | (self.knots < d[:, None]), torch.inf).argmin(1)
        outside = ((d < self.knots.min(1).values) | (d > self.knots.max(1).values))
        if bool(outside.any()):
            raise ValueError('No extrapolation outside measured range')
        metadata = dict(distance_mean=float(distance[rows, ix].mean()),
                        distance_max=float(distance[rows, ix].max()),
                        exact_match_fraction=float((distance[rows, ix] == 0).float().mean()),
                        adjacent_logit_jump=float((self.responses[rows, upper]-self.responses[rows, lower]).abs().mean()))
        return dz, metadata


def finite_pool(net, t, layer, receivers, y, k=3, penalty=1., pool=None):
    """Stream receiver tables; retain scalar scores only, not edge×sample logits."""
    j, p = targets(t['logits'], y, k)
    result = {}
    for v in receivers:
        with net.meter.section('response_preparation'):
            table = ResponseTable(net, t, layer, v)
        if pool is None:
            us = ((net.codes[layer][v] == 0) & (t['inputs'][layer] != 0).any(0)).nonzero().flatten().tolist()
            edges = [Edge(layer, v, u, s) for u in us for s in (-1, 1)]
        else:
            edges = [e for e in pool if e.v == v]
        with net.meter.section('edge_scoring'):
            for e in edges:
                d = net.scales[layer]*e.sign*t['inputs'][layer][:, e.u]
                dz, info = table.lookup(d)
                result[e] = dict(**scores(t['logits'], dz, y, j, p, penalty), **info,
                                 valid_knots_mean=float(table.valid.sum(1).float().mean()), approximate=True)
        del table
    return result


def top_unique(values, q, score):
    result, seen = [], set()
    for edge in sorted(values, key=lambda e: (-values[e][score], e)):
        key = (edge.layer, edge.v, edge.u)
        if key not in seen:
            seen.add(key)
            result.append(edge)
        if len(result) >= q:
            break
    return result


def random_edges(net, t, layer, rng, q):
    valid = (net.codes[layer] == 0) & (t['inputs'][layer] != 0).any(0)[None, :]
    indices = valid.nonzero().cpu().numpy()
    chosen = rng.choice(len(indices), min(q, len(indices)), replace=False)
    return [Edge(layer, int(indices[i, 0]), int(indices[i, 1]), int(rng.choice([-1, 1]))) for i in chosen]


@torch.no_grad()
def small_difference(net, t, layer, receivers, y, radius=.01):
    """History-free auxiliary using ORDINARY suffix, not v6 stable_suffix."""
    z = t['outputs'][layer]
    eps = radius*z.square().mean(-1).sqrt().clamp_min(.1)
    result = {}
    with net.meter.section('ordinary_small_difference'):
        for v in receivers:
            plus = net.inject(t, layer, v, eps)
            minus = net.inject(t, layer, v, -eps)
            sensitivity = (F.cross_entropy(plus, y, reduction='none')-
                           F.cross_entropy(minus, y, reduction='none'))/(2*eps)
            g = net.scales[layer]*(sensitivity[:, None]*t['inputs'][layer]).mean(0)
            for u in (net.codes[layer][v] == 0).nonzero().flatten().tolist():
                for s in (-1, 1):
                    result[Edge(layer, v, u, s)] = dict(small=-float(g[u])*s)
    return result


class LegacySensitivity:
    """Exact existing GPU proposal engine. Construction cost must be timed by caller."""
    def __init__(self, net, layer, batch, evidence=None, pool=None):
        from moment_vector_engine import MomentVectorEngine
        self.engine = MomentVectorEngine(layer, batch=batch, radius=.01, moment='rms', pool=pool)
        if evidence is not None:
            self.engine.first.copy_(torch.as_tensor(evidence['first']))
            self.engine.second.copy_(torch.as_tensor(evidence['second']))
            self.engine.t = int(evidence['t'])
        self.net = net

    @torch.no_grad()
    def measure(self, x, y):
        e, net = self.engine, self.net
        c = torch.cat([c.flatten() for c in net.codes])
        with net.meter.section('legacy_sensitivity_rms'):
            nested = e.propose(c, net.scales, x, y, None).clone()
            q = e.first/(1-.9**e.t)/((e.second/(1-.99**e.t)).sqrt()+1e-8)
            q = q.reshape(net.codes[e.layer].shape).clone()
            g = e.gradient.reshape(q.shape).clone()
            # Vectorized stable_suffix sees candidate*B rows at its GEMM.
            net.meter.add('legacy_full_trace', 0, len(x))
            for l in range(len(net.codes)):
                net.meter.add('linear', l, len(x))
            width = net.codes[e.layer].shape[0]
            net.meter.add('stable_suffix_vectorized', e.layer, 2*width*len(x))
            for l in range(e.layer+1, len(net.codes)):
                net.meter.add('stable_linear', l, 2*width*len(x))
        return g, q, nested


def sensitivity_pool(net, layer, q, g=None):
    result = {}
    for v, u in (net.codes[layer] == 0).nonzero().tolist():
        for s in (-1, 1):
            result[Edge(layer, v, u, s)] = dict(rms=-s*float(q[v, u]),
                raw=-s*float(g[v, u]) if g is not None else None)
    return result
