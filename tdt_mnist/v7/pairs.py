"""Capped weight-graph search; two openings are measured together, never added."""
from collections import defaultdict
from itertools import product
import numpy as np
from .proposals import Edge
from .audit import measured, metric


def bounded_paths(net, rng, beam=64, per_node=2, pair_cap=8, fanout=8):
    """DAG states (node, zero-count) retain at most per_node paths; global beam.

    RMS/A8 dependencies are deliberately absent from this potential graph.
    Identity residual routes bypass both linear edges without adding a zero.
    All sources are possible; no current-activation pruning.
    """
    codes = [c.cpu().numpy() for c in net.codes]

    def prune(states):
        rng.shuffle(states)
        kept, counts = [], defaultdict(int)
        for node, edges in states:
            key = (node, len(edges))
            if counts[key] < per_node:
                kept.append((node, edges))
                counts[key] += 1
            if len(kept) >= beam:
                break
        return kept

    def linear(states, layer):
        expanded = []
        for u, edges in states:
            # Cap outgoing degree before path expansion; never enumerate all paths.
            order = rng.permutation(codes[layer].shape[0])[:fanout]
            for v in order:
                extra = ((layer, int(v), int(u)),) if codes[layer][v, u] == 0 else ()
                if len(edges)+len(extra) <= 2:
                    expanded.append((int(v), edges+extra))
        return prune(expanded)

    states = [(int(u), ()) for u in rng.permutation(codes[0].shape[1])[:beam]]
    states = linear(states, 0)
    for b in range(net.blocks):
        branch = linear(linear(states, 1+2*b), 2+2*b)
        states = prune(states+branch)
    states = linear(states, net.last)
    pairs = []
    for _, edges in states:
        if len(edges) == 2 and edges not in pairs:
            pairs.append(edges)
        if len(pairs) >= pair_cap:
            break
    return pairs


def matched_pairs(net, path_pairs, rng, sensitivity=None):
    """Same layer pairs, two distinct zero weights; four signs for every arm."""
    random_pairs, ranked_pairs = [], []
    for pair in path_pairs:
        rr, ss = [], []
        for l, _, _ in pair:
            choices = [tuple([l]+v) for v in (net.codes[l] == 0).nonzero().tolist()]
            random_choices = [e for e in choices if e not in rr]
            rr.append(random_choices[int(rng.integers(len(random_choices)))])
            if sensitivity is not None:
                ranked = sorted((e for e in choices if e not in ss), key=lambda e: -abs(float(sensitivity[l][e[1], e[2]])))
                ss.append(ranked[0])
        random_pairs.append(tuple(rr))
        if ss:
            ranked_pairs.append(tuple(ss))
    return dict(path=path_pairs, random=random_pairs, sensitivity=ranked_pairs)


def measure_pair(net, pair, x, y, chunk=256):
    base = metric(net.forward(x), y)
    rows = []
    for sa, sb in product((-1, 1), repeat=2):
        a, b = Edge(*pair[0], sa), Edge(*pair[1], sb)
        ma = metric(measured(net, [a], x, chunk), y)
        mb = metric(measured(net, [b], x, chunk), y)
        mab = metric(measured(net, [a, b], x, chunk), y)
        rows.append(dict(a=a.tuple(), b=b.tuple(), delta_ce_a=ma['ce']-base['ce'],
            delta_ce_b=mb['ce']-base['ce'], delta_ce_ab=mab['ce']-base['ce'],
            interaction=mab['ce']-ma['ce']-mb['ce']+base['ce'],
            correct_gain_ab=mab['correct']-base['correct'],
            synergistic_improvement=bool(ma['ce']>=base['ce'] and mb['ce']>=base['ce'] and mab['ce']<base['ce'])))
    return rows
