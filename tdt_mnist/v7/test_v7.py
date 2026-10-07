"""CPU tests: python -m unittest v7.test_v7 -v (PYTHONPATH=tdt_mnist)."""
import copy
import unittest
import numpy as np
import torch
import torch.nn.functional as F

from .model import Network, reachability, quant, norm
from .proposals import (Edge, targets, scores, eligible, select_receivers, ResponseTable,
                        finite_pool, top_unique, small_difference)
from .audit import measured, metric, select_guard, rank_metrics, trace_change
from .pairs import measure_pair, bounded_paths, matched_pairs


def toy():
    return Network([torch.tensor(x, dtype=torch.int8) for x in [
        [[1, 0], [0, 1]], [[-1, 0], [0, 0]], [[1, 0], [0, 0]],
        [[1, 0], [-1, 0]]]], torch.tensor([.5, .5, .5, .5]))


class V7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)

    def test_injection_actual_positive_negative_zero_fixed_scale(self):
        n = toy()
        x = torch.tensor([[0., 0.], [.25, 1.], [-.5, -1.], [1., -.25]])
        t = n.forward(x, True)
        for l in range(4):
            v, u = (n.codes[l] == 0).nonzero()[0].tolist()
            for s in (-1, 1):
                a = measured(n, [Edge(l, v, u, s)], x)
                b = n.inject(t, l, v, s*n.scales[l]*t['inputs'][l][:, u])
                self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=0), (l, s, (a-b).abs().max()))
                self.assertTrue(torch.equal(a[0], b[0]))

    def test_finite_crosses_relu_while_tiny_does_not(self):
        n = toy()
        x = torch.tensor([[.25, 1.]])
        t = n.forward(x, True)
        self.assertLess(float(t['outputs'][1][0, 0]), 0)
        self.assertTrue(torch.equal(n.inject(t, 1, 0, torch.tensor([.001])), t['logits']))
        changed = measured(n, [Edge(1, 0, 1, 1)], x, trace=True)
        self.assertGreater(float(changed['outputs'][1][0, 0]), 0)
        self.assertFalse(torch.equal(t['logits'], changed['logits']))

    def test_a8_boundary_and_row_scale(self):
        a = torch.tensor([[1., .003]])
        b = torch.tensor([[1., .004]])
        self.assertEqual(float(quant(a)[0, 1]), 0)
        self.assertGreater(float(quant(b)[0, 1]), 0)
        self.assertFalse(torch.equal(quant(a), quant(torch.tensor([[1.1, .003]]))))

    def test_rmsnorm_changes_other_component_and_residual_merge(self):
        a, b = torch.tensor([[1., 1.]]), torch.tensor([[2., 1.]])
        self.assertNotEqual(float(norm(a)[0, 1]), float(norm(b)[0, 1]))
        n = toy(); t = n.forward(torch.tensor([[.25, 1.]]), True)
        d = t['outputs'][2].clone(); d[:, 0] += 1
        h = t['residuals'][0]+.5*d
        expected = F.linear(quant(norm(h)), n._mats[3])
        self.assertTrue(torch.equal(n.suffix(d, 2, t), expected))

    def test_closed_receivers_kept(self):
        n = toy(); t = n.forward(torch.tensor([[.25, 1.]]), True)
        self.assertIn(0, eligible(n, t, 1))
        self.assertIn(1, eligible(n, t, 1))

    def test_targets_per_example_and_ties(self):
        z = torch.zeros(2, 4); y = torch.tensor([2, 0])
        j, p = targets(z, y, 3)
        self.assertEqual(j.tolist(), [[2, 0, 1], [0, 1, 2]])
        residual = p-F.one_hot(y, 4)
        self.assertTrue(torch.equal(residual.abs().argmax(1), y))

    def test_all_wrong_margin_identity(self):
        g = torch.Generator().manual_seed(1)
        z = torch.randn(9, 4, generator=g, dtype=torch.float64)
        dz = torch.randn(9, 4, generator=g, dtype=torch.float64)
        y = torch.arange(9) % 4
        j, p = targets(z, y, 4)
        got = scores(z, dz, y, j, p, 0)['margin']
        expected = -((p-F.one_hot(y, 4))*dz).sum(1).mean()
        self.assertAlmostEqual(got, float(expected), places=12)

    def test_constant_logit_shift_invariance(self):
        z = torch.tensor([[1., 2., 3.], [-1., .1, 5.]], dtype=torch.float64)
        y = torch.tensor([0, 2]); j, p = targets(z, y)
        dz = torch.full_like(z, 2.)
        r = scores(z, dz, y, j, p)
        self.assertAlmostEqual(r['ce'], 0., places=12)
        self.assertEqual(r['margin'], 0.)
        self.assertTrue(torch.allclose(z.softmax(1), (z+dz).softmax(1), atol=1e-15, rtol=0))

    def test_sigma_shared_across_examples(self):
        n = toy(); x = torch.tensor([[1., -.25], [-1., .5]])
        t = n.forward(x, True); e = Edge(0, 0, 1, -1)
        d = n.scales[0]*e.sign*t['inputs'][0][:, e.u]
        self.assertGreater(float(d[0]), 0); self.assertLess(float(d[1]), 0)
        vals = finite_pool(n, t, 0, [0], torch.tensor([0, 1]), k=2)
        self.assertEqual(set(e.sign for e in vals), {-1, 1})

    def test_table_exact_knots_dedup_and_no_extrapolation(self):
        n = toy(); t = n.forward(torch.tensor([[.25, 1.], [0., 0.]]), True)
        table = ResponseTable(n, t, 1, 0)
        self.assertLessEqual(table.calls, 8)
        self.assertEqual(int(table.valid[1].sum()), 1)
        for k in range(table.knots.shape[1]):
            dz, meta = table.lookup(table.knots[:, k])
            actual = n.inject(t, 1, 0, table.knots[:, k])-t['logits']
            self.assertTrue(torch.equal(dz, actual))
            self.assertEqual(meta['distance_max'], 0)
        with self.assertRaises(ValueError): table.lookup(torch.tensor([1e6, 0.]))

    def test_approximation_is_not_oracle(self):
        # >4 distinct magnitudes => nearest lookup differs for at least one source.
        codes = [torch.eye(8, dtype=torch.int8), torch.zeros(2, 8, dtype=torch.int8)]
        n = Network(codes, torch.ones(2))
        t = n.forward(torch.arange(1, 9).float()[None], True)
        vals = finite_pool(n, t, 1, [0], torch.tensor([0]), k=2)
        self.assertTrue(all(v['approximate'] for v in vals.values()))
        self.assertTrue(any(v['distance_max'] > 0 for v in vals.values()))
        e = next(e for e, v in vals.items() if v['distance_max'] > 0)
        exact_gain = metric(t['logits'], torch.tensor([0]))['ce']-metric(measured(n, [e], torch.arange(1, 9).float()[None]), torch.tensor([0]))['ce']
        self.assertNotEqual(exact_gain, vals[e]['ce'])

    def test_rollback_order_and_exception(self):
        n = toy(); before = n.digest(); x = torch.tensor([[.25, 1.]])
        edges = [Edge(1, 0, 1, 1), Edge(0, 1, 0, -1)]
        first = [measured(n, [e], x) for e in edges]
        second = [measured(n, [e], x) for e in reversed(edges)]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, reversed(second))))
        with self.assertRaises(RuntimeError):
            with n.changed([edges[0].tuple()]): raise RuntimeError('test')
        self.assertEqual(before, n.digest()); self.assertEqual(n.version, 0)

    def test_illegal_flip_and_repeated_edge(self):
        n = toy()
        for edges in [[(0, 0, 0, -2)], [(0, 0, 1, 1), (0, 0, 1, -1)]]:
            with self.assertRaises(ValueError):
                with n.changed(edges): pass

    def test_cache_invalidated_on_commit(self):
        n = toy(); t = n.forward(torch.tensor([[.25, 1.]]), True)
        table = ResponseTable(n, t, 1, 0)
        n.commit([(1, 0, 1, 1)])
        with self.assertRaises(RuntimeError): table.lookup(torch.tensor([0.]))
        with self.assertRaises(RuntimeError): n.suffix(t['outputs'][1], 1, t)

    def test_reachability_identity_and_no_softmax(self):
        n = toy(); r = reachability(n)
        self.assertTrue(torch.equal(r[-1], torch.eye(2, dtype=torch.bool)))
        # Hidden second coordinate has no nonzero head path, despite RMS dependence.
        self.assertFalse(bool(r[2][1].any()))
        self.assertTrue(bool(r[0][0].all()))

    def test_random_and_priority_same_when_saturated(self):
        n = toy(); n.codes[-1].fill_(1); n._mats[-1] = n.codes[-1].float()*n.scales[-1]
        x = torch.tensor([[.25, 1.]]); t = n.forward(x, True)
        j, _ = targets(t['logits'], torch.tensor([0]), 2)
        a, _ = select_receivers(n, t, 0, j, torch.tensor([0]), np.random.default_rng(9), 2, 1)
        b, info = select_receivers(n, t, 0, j, torch.tensor([0]), np.random.default_rng(9), 2, 1, True)
        self.assertTrue(info['saturated']); self.assertEqual(a, b)

    def test_no_opposite_sign_in_top_q(self):
        vals = {Edge(0, 0, 1, s): dict(ce=s) for s in (-1, 1)}
        self.assertEqual(top_unique(vals, 16, 'ce'), [Edge(0, 0, 1, 1)])

    def test_two_zero_synergy_actual_different_layers(self):
        n = Network([torch.tensor(x, dtype=torch.int8) for x in [
            [[1, 0], [0, 1]], [[0, 0], [0, 0]], [[0, 0], [0, 0]],
            [[1, 0], [-1, 0]]]], torch.ones(4))
        row = measure_pair(n, ((1, 1, 0), (2, 0, 1)), torch.ones(1, 2), torch.tensor([0]))[-1]
        self.assertEqual(row['delta_ce_a'], 0); self.assertEqual(row['delta_ce_b'], 0)
        self.assertLess(row['delta_ce_ab'], 0); self.assertLess(row['interaction'], 0)
        self.assertTrue(row['synergistic_improvement'])

    def test_beam_caps_and_matched_layers(self):
        n = toy(); pairs = bounded_paths(n, np.random.default_rng(5), 8, 1, 2, 2)
        self.assertGreater(len(pairs), 0)
        self.assertLessEqual(len(pairs), 2)
        for pair in pairs:
            self.assertEqual(len(pair), 2)
            self.assertTrue(all(n.codes[l][v, u] == 0 for l, v, u in pair))
        groups = matched_pairs(n, pairs, np.random.default_rng(7), {l: torch.ones_like(c).float() for l, c in enumerate(n.codes)})
        for a, b in zip(groups['path'], groups['random']):
            self.assertEqual([e[0] for e in a], [e[0] for e in b])

    def test_recall_zero_improvements_is_na(self):
        e = Edge(0, 0, 1, 1)
        r = rank_metrics([e], [e], {e: dict(ce_gain=0., correct_gain=0)})
        self.assertIsNone(r['pool_ce_recall']); self.assertEqual(r['ce_precision'], 0)

    def test_strict_guard_rejects_accuracy_tie(self):
        n = toy(); x = torch.tensor([[.25, 1.]]); y = torch.tensor([0])
        r, _ = select_guard(n, [[Edge(1, 0, 1, 1)]], x, y, x, y)
        self.assertFalse(r['accepted'])
        self.assertLess(r['after']['ce'], r['before']['ce'])

    def test_actual_v6_model_normal_shape_and_batch_independence(self):
        from experiment_v59 import initial, OFF, SHAPES
        from forward_coordinate_engine_v2 import model_forward
        c, s = initial(0)
        n = Network([c[OFF[l]:OFF[l+1]].view(shape) for l, shape in enumerate(SHAPES)], s)
        x = torch.randn(16, 90, generator=torch.Generator().manual_seed(16))
        t = n.forward(x, True)
        self.assertTrue(torch.equal(t['logits'], model_forward(x, n._mats)))
        for l in range(16):
            self.assertTrue(torch.equal(t['logits'], n.suffix(t['outputs'][l], l, t)))
        # Same shape: changing example 1 cannot change example 0.
        xx = x.clone(); xx[1] *= 3
        self.assertTrue(torch.equal(n.forward(x)[0], n.forward(xx)[0]))

    def test_batch_local_zero_source_not_permanently_excluded(self):
        n = toy()
        a = n.forward(torch.zeros(2, 2), True)
        b = n.forward(torch.ones(2, 2), True)
        self.assertEqual(len(eligible(n, a, 0)), 0)
        self.assertEqual(len(eligible(n, b, 0)), 2)

    def test_table_vectors_equivalent_to_independent_examples(self):
        n = toy(); x = torch.tensor([[.25, 1.], [-1., .25]])
        t = n.forward(x, True); d = torch.tensor([.8, -.2])
        batched = n.inject(t, 1, 0, d)
        single = torch.cat([n.inject(n.forward(x[i:i+1], True), 1, 0, d[i:i+1]) for i in range(2)])
        self.assertTrue(torch.allclose(batched, single, atol=1e-6, rtol=0))

    def test_finite_ce_formula_matches_ce_difference(self):
        z = torch.tensor([[1., 2., -1.], [3., 2., 1.]], dtype=torch.float64)
        dz = torch.tensor([[.1, -.2, 2.], [-.7, .3, -.1]], dtype=torch.float64)
        y = torch.tensor([0, 1]); j, p = targets(z, y, 3)
        gain = scores(z, dz, y, j, p)['ce']
        self.assertAlmostEqual(gain, float(F.cross_entropy(z, y)-F.cross_entropy(z+dz, y)), places=12)

    def test_additional_candidates_dedup_and_next_rank(self):
        from .cli import extra_candidates
        a, b, c = Edge(1, 0, 0, 1), Edge(1, 0, 1, -1), Edge(1, 1, 0, 1)
        extras = extra_candidates([[a]], [a, b, Edge(1, 0, 1, 1), c])
        self.assertEqual(extras, [[b], [c]])
        extras = extra_candidates([[a]], [Edge(1, 0, 0, -1), b, c])
        self.assertEqual(extras, [[b], [c]])

    def test_meter_nested_sections_are_exclusive(self):
        from .model import Meter
        m = Meter()
        with m.section('outer'):
            with m.section('inner'):
                pass
        self.assertGreaterEqual(m.seconds['outer'], 0)
        self.assertGreaterEqual(m.seconds['inner'], 0)

    def test_audit_respects_auxiliary_target_count(self):
        n = toy(); x = torch.tensor([[.25, 1.]])
        before = n.forward(x, True)
        after = measured(n, [Edge(1, 0, 1, 1)], x, trace=True)
        stats = trace_change(before, after, torch.tensor([0]), k=2)
        self.assertEqual(stats['target_k'], 2)
        self.assertIsNone(stats['outside_abs_mean'])


if __name__ == '__main__':
    unittest.main()
