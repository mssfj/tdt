"""E22 persistent edge counters; original candidate generation and action selector."""
import numpy as np
import torch
import train
from gpu_graph_optimizations import compact_schedule

POLICIES = {'E22a': ('reset', None), 'E22b': ('fired', None),
            'E22c': ('fired', 256), 'E22d': ('fired', 1024), 'E22e': ('never', None)}


class CounterBank:
    def __init__(self, n, condition):
        self.mode, self.ttl = POLICIES[condition]
        self.c = torch.zeros((n, 2), dtype=torch.int8)
        self.counts = torch.zeros((n, 2), dtype=torch.int32)
        self.born = torch.full((n,), -1, dtype=torch.int32)
        self.birth_scale = torch.zeros(n, dtype=torch.float64)
        self.last_seen = torch.zeros(n, dtype=torch.int32)
        self.last_seen_total = torch.zeros(n, dtype=torch.int64)
        self.last_from = torch.full((n,), 2, dtype=torch.int8)
        self.last_fire = torch.zeros(n, dtype=torch.int32)

    def clear(self, indices):
        self.c[indices] = 0
        self.counts[indices] = 0
        self.born[indices] = -1
        self.birth_scale[indices] = 0

    def begin(self, indices, step, scale, total_fires):
        old_born = self.born[indices].clone()
        old_counts = self.counts[indices].clone()
        age = torch.where(old_born >= 0, step-old_born, 0)
        expired = (old_born >= 0) & (age >= self.ttl) if self.ttl is not None else torch.zeros(len(indices), dtype=torch.bool)
        if self.mode == 'reset':
            self.clear(indices)
        elif expired.any():
            self.clear(indices[expired])
        new = self.born[indices] < 0
        self.born[indices[new]] = step
        self.birth_scale[indices[new]] = scale
        seen = self.last_seen[indices] > 0
        gap = torch.where(seen, step-self.last_seen[indices], 0)
        other = torch.where(seen, total_fires-self.last_seen_total[indices], 0)
        return dict(c=self.c[indices].clone(), counts=self.counts[indices].clone(),
            age=step-self.born[indices], born=self.born[indices].clone(),
            birth_scale=self.birth_scale[indices].clone(), gap=gap, other_fires=other,
            expired=expired, prior_count=old_counts.sum(1), old_age=age)

    def finish(self, indices, c, counts, before, proposal, step, total_fires):
        self.c[indices] = c
        self.counts[indices] = counts
        changed = (before != proposal).nonzero().flatten()
        reverse = (self.last_fire[changed] > 0) & (self.last_from[changed] == proposal[changed])
        reverse_gap = step-self.last_fire[changed][reverse]
        self.last_from[changed] = before[changed]
        self.last_fire[changed] = step
        self.last_seen[indices] = step
        self.last_seen_total[indices] = total_fires+len(changed)
        if self.mode == 'reset':
            self.clear(indices)
        elif self.mode == 'fired':
            self.clear(changed)
        return dict(reverse_fires=int(reverse.sum()), reverse_gap_sum=int(reverse_gap.sum()))

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if isinstance(v, torch.Tensor)}


def accumulate_raw(initial_c, initial_counts, votes, edges):
    c, counts = initial_c.clone(), initial_counts.clone()
    local = torch.arange(len(c))
    saturated = 0
    for q, edge in zip(votes, edges):
        raw = c[local, edge].int()+q.int()
        saturated += int((raw.abs() > 127).sum())
        c[local, edge] = raw.clamp(-127, 127).to(torch.int8)
        counts[local, edge] += 1
    return c, counts, saturated


def numpy_accumulate(c, counts, votes, edges):
    """Independent reference, also used to audit recorded raw votes."""
    c, counts = c.astype(np.int16, copy=True), counts.copy()
    local = np.arange(len(c))
    saturated = 0
    for q, edge in zip(votes, edges):
        raw = c[local, edge]+q.astype(np.int16)
        saturated += int(np.count_nonzero(np.abs(raw) > 127))
        c[local, edge] = np.clip(raw, -127, 127)
        counts[local, edge] += 1
    return c.astype(np.int8), counts, saturated


@torch.no_grad()
def epoch(model, x, y, args, generator, scale, batch_generator, evaluator, bank, step, total_fires):
    plan = compact_schedule(model, x, args, generator, batch_generator)
    losses, _ = evaluator.evaluate(model, plan)
    assert torch.isfinite(losses).all()
    differences = losses[::2]-losses[1::2]
    # Exactly the scalar arithmetic order of train.accumulate, one measurement at a time.
    votes = []
    for j in range(args.measurements):
        signal = -differences[j]*plan.phi[j]/scale
        votes.append((signal.sign()*(plan.uniforms[j] < signal.clamp(-1, 1).abs())).to(torch.int8))
    votes = torch.stack(votes)
    prior = bank.begin(plan.indices, step, scale, total_fires)
    c, counts, saturated = accumulate_raw(prior['c'], prior['counts'], votes, plan.edges)
    fresh_c, fresh_counts, _ = accumulate_raw(torch.zeros_like(c), torch.zeros_like(counts), votes, plan.edges)
    proposals = []
    for ev, ct in ((c, counts), (fresh_c, fresh_counts)):
        selected, _ = train.select_actions(model.weights[plan.indices], ev, ct, torch.arange(len(plan.indices)),
                                           args.threshold, args.max_fires, scale)
        proposal = model.weights.clone()
        proposal[plan.indices] = selected
        proposals.append(proposal)
    absolute = [float(d.abs()) for d in differences]
    new_scale = max(args.min_scale, (1-args.scale_ema)*scale+args.scale_ema*sorted(absolute)[len(absolute)//2])
    reused = prior['counts'].sum(1) > 0
    seen = prior['gap'] > 0
    stats = dict(saturation_rate=saturated/(len(plan.indices)*args.measurements), saturated_votes=saturated,
        reuse_fraction=float(reused.float().mean()), expired_coordinates=int(prior['expired'].sum()),
        age_mean=float(prior['age'].float().mean()), age_max=int(prior['age'].max()),
        revisit_coordinates=int(seen.sum()), revisit_gap_sum=int(prior['gap'].sum()),
        other_fires_sum=int(prior['other_fires'].sum()), count_mean=float(counts.float().mean()), count_max=int(counts.max()),
        scale_birth_ratio_mean=float((scale/prior['birth_scale']).mean()))
    stats.update(bank.finish(plan.indices, c, counts, model.weights, proposals[0], step, total_fires))
    snapshot = dict(indices=plan.indices, prior=prior, c=c, counts=counts, fresh_c=fresh_c, fresh_counts=fresh_counts,
                    votes=votes, edges=plan.edges.to(torch.int8), proposals=torch.stack(proposals))
    encoded = ((votes+1)*2+plan.edges).to(torch.uint8)
    return proposals[0], new_scale, stats, snapshot, encoded


def unit_checks():
    checks = []
    for condition in POLICIES:
        bank = CounterBank(4, condition)
        idx = torch.tensor([0, 2])
        before = torch.tensor([0, 0, -1, 0], dtype=torch.int8)
        proposal = before.clone()
        proposal[0] = 1
        p = bank.begin(idx, 1, .02, 0)
        assert not p['counts'].any()
        bank.finish(idx, torch.tensor([[10, 20], [30, 40]], dtype=torch.int8),
                    torch.full((2, 2), 50, dtype=torch.int32), before, proposal, 1, 0)
        if condition == 'E22a':
            assert not bank.c.any() and not bank.counts.any()
        elif condition == 'E22e':
            assert bank.c[0].tolist() == [10, 20] and bank.counts[0].tolist() == [50, 50]
        else:
            assert not bank.c[0].any() and not bank.counts[0].any()
            assert bank.c[2].tolist() == [30, 40]
        if bank.ttl:
            p = bank.begin(torch.tensor([2]), bank.ttl, .03, 7)
            assert p['counts'].sum() == 100 and int(bank.born[2]) == 1
            p = bank.begin(torch.tensor([2]), bank.ttl+1, .03, 7)
            assert not p['counts'].any() and bool(p['expired'][0])
            assert int(bank.born[2]) == bank.ttl+1
        checks.append(condition)
    rng = np.random.default_rng(22)
    c = rng.integers(-127, 128, (128, 2), dtype=np.int16).astype(np.int8)
    c[0] = [127, -127]
    counts = rng.integers(0, 500, (128, 2), dtype=np.int32)
    q = rng.integers(-1, 2, (128, 128), dtype=np.int8)
    edges = rng.integers(0, 2, (128, 128), dtype=np.int8)
    q[:2, 0] = [1, -1]
    edges[:2, 0] = [0, 1]
    actual = accumulate_raw(torch.from_numpy(c), torch.from_numpy(counts), torch.from_numpy(q), torch.from_numpy(edges).long())
    expected = numpy_accumulate(c, counts, q, edges)
    assert np.array_equal(actual[0].numpy(), expected[0]) and np.array_equal(actual[1].numpy(), expected[1])
    assert actual[2] == expected[2] and actual[2] >= 2
    return dict(passed=True, policies=checks, ttl_boundary_and_no_extension=True, both_edge_reset=True,
                full_retention=True, raw_vote_reference_equal=True, saturation_checked=True)
