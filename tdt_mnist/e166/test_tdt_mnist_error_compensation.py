"""No-download smoke tests for tdt_mnist_error_compensation.py."""
import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tdt_mnist_error_compensation import (
    Candidate, IMAGE_DIM, N_PARAMS, TernaryMLP, evaluate, load_mnist,
    optimize_one, qrelu8, quantize_images, self_test,
)


class TDTTests(unittest.TestCase):
    def test_parameter_count_and_requantization(self):
        self.assertEqual(N_PARAMS, 9936)
        vals = np.array([-1000, -1, 0, 1, 12, 10000], dtype=np.int32)
        self.assertEqual(qrelu8(vals, 3).dtype, np.int8)
        self.assertTrue(np.array_equal(qrelu8(vals, 3), [0, 0, 0, 0, 4, 127]))

    def test_delta_forward_and_reversibility(self):
        m = TernaryMLP(seed=13)
        rng = np.random.default_rng(43)
        x = rng.integers(0, 128, size=IMAGE_DIM, dtype=np.int8)
        st = m.forward_one(x)
        for layer in [1, 2, 3]:
            w = {1: m.w1, 2: m.w2, 3: m.w3}[layer]
            row, col = map(int, np.argwhere(w < 1)[0])
            c = Candidate(layer, row, col, 1, 0)
            before = st.zraw.copy()
            m.update_exact(st, c)
            self.assertTrue(np.array_equal(st.zraw, m.forward_one(x).zraw))
            m.update_exact(st, Candidate(layer, row, col, -1, 0))
            self.assertTrue(np.array_equal(st.zraw, before))

    def test_multi_layer_transaction_rollback(self):
        m = TernaryMLP(seed=93)
        x = np.random.default_rng(11).integers(0, 128, IMAGE_DIM, dtype=np.int8)
        st = m.forward_one(x)
        old = m.forward_one(x)
        prev_w = [m.w1.copy(), m.w2.copy(), m.w3.copy()]
        actions = []
        for layer in (1, 2, 3, 1, 3):
            w = {1: m.w1, 2: m.w2, 3: m.w3}[layer]
            row, col = map(int, np.argwhere(w < 1)[-1])
            c = Candidate(layer, row, col, 1, 0)
            actions.append(c)
            m.update_exact(st, c)
            fresh = m.forward_one(x)
            self.assertTrue(np.array_equal(st.zraw, fresh.zraw))
            self.assertTrue(np.array_equal(st.raw2, fresh.raw2))
        for c in reversed(actions):
            m.update_exact(st, Candidate(c.layer, c.row, c.col, -1, 0))
        for original, now in zip(prev_w, [m.w1, m.w2, m.w3]):
            self.assertTrue(np.array_equal(original, now))
        self.assertTrue(np.array_equal(st.zraw, old.zraw))
        self.assertTrue(np.array_equal(st.raw1, old.raw1))
        self.assertTrue(np.array_equal(st.raw2, old.raw2))

    def test_single_sample_ce_only_improves(self):
        m = TernaryMLP(seed=43)
        x = np.random.default_rng(17).integers(0, 128, size=IMAGE_DIM, dtype=np.int8)
        for _ in range(10):
            st = optimize_one(m, x, 2, max_updates=3, max_retries=3,
                              max_compensations=3, min_ce_gain=1e-7,
                              target_ce=-1.0, compensation_mode="margin",
                              debug_check=True)
            self.assertLessEqual(st.ce_after, st.ce_before + 1e-9)

    def test_idx_loader_and_batch_forward(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pixels = np.array([0, 255] + [128] * (4 * IMAGE_DIM - 2), dtype=np.uint8)
            labels = np.array([1, 7, 4, 3], dtype=np.uint8)
            for name in ("train", "t10k"):
                with gzip.open(root / f"{name}-images-idx3-ubyte.gz", "wb") as f:
                    f.write(struct.pack(">IIII", 2051, 4, 28, 28))
                    f.write(pixels.tobytes())
                with gzip.open(root / f"{name}-labels-idx1-ubyte.gz", "wb") as f:
                    f.write(struct.pack(">II", 2049, 4))
                    f.write(labels.tobytes())
            tx, ty, vx, vy = load_mnist(root, 3, 2)
            self.assertEqual(tx.shape, (3, IMAGE_DIM))
            self.assertEqual(vx.shape, (2, IMAGE_DIM))
            self.assertEqual(int(tx[0, 1]), 127)
            self.assertTrue(np.array_equal(ty, labels[:3]))
            model = TernaryMLP(seed=1)
            scores = model.forward_batch_raw(tx)
            for i in range(3):
                self.assertTrue(np.array_equal(scores[i], model.forward_one(tx[i]).zraw))
            loss, accuracy = evaluate(model, vx, vy)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(0 <= accuracy <= 1)


if __name__ == "__main__":
    unittest.main()