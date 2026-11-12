#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E166 TDT experiment: output-error guided, all-layer ternary transition search.

Architecture: 784 -> 12 -> 24 -> 10, 9,936 trainable ternary weights.
Hidden activations: signed INT8 storage (ReLU outputs 0..127).
Biases and backpropagation/STE are not used.

For each sample:
  1. Cache a full forward pass (integer preactivations and INT8 activations).
  2. Find, for EVERY layer, a legal one-step ternary transition maximizing
     the increase of the correct-class logit. Choose the global best.
  3. Apply provisionally using an exact, local/suffix *delta forward*.
  4. Only then evaluate cross entropy. If it got worse / did not improve,
     locate the wrong class contributing most to the CE increase and search
     all layers again, maximizing the correct-vs-wrong logit margin.
  5. Accept the whole sequence only if CE improved; otherwise undo it and
     try another primary candidate. Repeat up to the configured budget.

CE is NEVER used to rank candidate transitions. It is used only for the
accept/rollback decision. Each sample is optimized independently; no
minibatch loss is used for selection or acceptance.

Dependencies: NumPy (no torchvision / PyTorch requirement).
Data are downloaded in standard MNIST IDX gzip format when absent.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import struct
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

IMAGE_DIM = 28 * 28
H1 = 12
H2 = 24
N_CLASSES = 10
N_PARAMS = IMAGE_DIM * H1 + H1 * H2 + H2 * N_CLASSES  # 9,936

MNIST_FILES = {
    "train-images-idx3-ubyte.gz": ("train", "images"),
    "train-labels-idx1-ubyte.gz": ("train", "labels"),
    "t10k-images-idx3-ubyte.gz": ("test", "images"),
    "t10k-labels-idx1-ubyte.gz": ("test", "labels"),
}
DATA_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)


def qrelu8(raw: np.ndarray | np.integer | int, divisor: int) -> np.ndarray | np.int8:
    """Quantized ReLU: round-to-nearest positive integer, saturate at 127.

    Signed preactivations are INT32; activation storage is np.int8.
    """
    if divisor < 1:
        raise ValueError("Quantization divisor must be >= 1")
    a = np.clip((np.asarray(raw, dtype=np.int32) + divisor // 2) // divisor, 0, 127)
    return a.astype(np.int8)


def quantize_images(pixel_uint8: np.ndarray) -> np.ndarray:
    """Map MNIST 0..255 to signed-INT8-compatible 0..127."""
    # 255 must map to +127, never +128 (which wraps to -128 in INT8).
    return (pixel_uint8.astype(np.uint16) // 2).astype(np.int8)


def download_file(path: Path) -> None:
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for base in DATA_MIRRORS:
        url = base + path.name
        temp = path.with_suffix(path.suffix + ".part")
        try:
            print(f"Downloading {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "TDT-MNIST/1.0"})
            with urllib.request.urlopen(req, timeout=60) as response, temp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            with gzip.open(temp, "rb") as stream:
                stream.read(16)  # Ensure that gzip can be opened.
            os.replace(temp, path)
            return
        except Exception as exc:
            last_error = exc
            temp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {path.name}: {last_error}")


def read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"Bad image IDX header: {path}")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051 or (rows, cols) != (28, 28):
            raise ValueError(f"Unexpected image IDX format: {path}")
        data = f.read()
    if len(data) != count * rows * cols:
        raise ValueError(f"Incorrect image count in {path}")
    return np.frombuffer(data, dtype=np.uint8).reshape(count, IMAGE_DIM).copy()


def read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError(f"Bad label IDX header: {path}")
        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"Unexpected label IDX format: {path}")
        data = f.read()
    if len(data) != count:
        raise ValueError(f"Incorrect label count in {path}")
    return np.frombuffer(data, dtype=np.uint8).copy()


def load_mnist(root: Path, train_limit: int, test_limit: int):
    root.mkdir(parents=True, exist_ok=True)
    for name in MNIST_FILES:
        download_file(root / name)
    train_x = read_idx_images(root / "train-images-idx3-ubyte.gz")
    train_y = read_idx_labels(root / "train-labels-idx1-ubyte.gz")
    test_x = read_idx_images(root / "t10k-images-idx3-ubyte.gz")
    test_y = read_idx_labels(root / "t10k-labels-idx1-ubyte.gz")
    if train_limit > 0:
        train_x, train_y = train_x[:train_limit], train_y[:train_limit]
    if test_limit > 0:
        test_x, test_y = test_x[:test_limit], test_y[:test_limit]
    return quantize_images(train_x), train_y, quantize_images(test_x), test_y


@dataclass(frozen=True)
class Candidate:
    # layer 3=output, 2=second hidden, 1=first hidden
    layer: int
    row: int
    col: int
    delta: int  # -1 or +1, adjacent ternary transition
    score: int  # Exact improvement in the specified RAW-logit objective


@dataclass
class SampleState:
    x: np.ndarray             # (784,), int8
    raw1: np.ndarray          # (12,), int32
    a1: np.ndarray            # (12,), int8
    raw2: np.ndarray          # (24,), int32
    a2: np.ndarray            # (24,), int8
    zraw: np.ndarray          # (10,), int32


@dataclass
class SampleStats:
    successes: int = 0
    primary_attempts: int = 0
    compensation_steps: int = 0
    rollbacks: int = 0
    accepted_comps: int = 0
    primary_worse: int = 0
    primary_no_improvement: int = 0
    repaired_from_worse: int = 0
    accept_layer1: int = 0
    accept_layer2: int = 0
    accept_layer3: int = 0
    ce_before: float = 0.0
    ce_after: float = 0.0


class TernaryMLP:
    def __init__(self, seed: int = 42, div1: int = 16,
                 div2: int = 3, logit_div: float = 24.0):
        if div1 < 1 or div2 < 1 or logit_div <= 0:
            raise ValueError("All quantization divisors must be positive")
        self.div1 = int(div1)
        self.div2 = int(div2)
        self.logit_div = float(logit_div)
        rng = np.random.default_rng(seed)
        # Every weight, including zeros, is explicitly stored as ternary INT8.
        self.w1 = rng.choice(np.array([-1, 0, 1], np.int8),
                             size=(H1, IMAGE_DIM), p=[0.35, 0.30, 0.35]).astype(np.int8)
        self.w2 = rng.choice(np.array([-1, 0, 1], np.int8),
                             size=(H2, H1), p=[0.35, 0.30, 0.35]).astype(np.int8)
        self.w3 = rng.choice(np.array([-1, 0, 1], np.int8),
                             size=(N_CLASSES, H2), p=[0.35, 0.30, 0.35]).astype(np.int8)

    def forward_one(self, x: np.ndarray) -> SampleState:
        x = np.asarray(x, dtype=np.int8)
        if x.shape != (IMAGE_DIM,):
            raise ValueError(f"Expected image shape ({IMAGE_DIM},), got {x.shape}")
        raw1 = self.w1.astype(np.int32) @ x.astype(np.int32)
        a1 = qrelu8(raw1, self.div1)
        raw2 = self.w2.astype(np.int32) @ a1.astype(np.int32)
        a2 = qrelu8(raw2, self.div2)
        zraw = self.w3.astype(np.int32) @ a2.astype(np.int32)
        return SampleState(x.copy(), raw1, a1, raw2, a2, zraw)

    def forward_batch_raw(self, x: np.ndarray) -> np.ndarray:
        raw1 = x.astype(np.int32) @ self.w1.T.astype(np.int32)
        a1 = qrelu8(raw1, self.div1)
        raw2 = a1.astype(np.int32) @ self.w2.T.astype(np.int32)
        a2 = qrelu8(raw2, self.div2)
        return a2.astype(np.int32) @ self.w3.T.astype(np.int32)

    def update_exact(self, st: SampleState, c: Candidate) -> None:
        """Apply one legal ternary step and update ONLY its downstream caches.

        Each of the three cases is mathematically identical to a new full
        forward pass for this sample; it is not a straight-through estimate.
        """
        if c.delta not in (-1, 1):
            raise ValueError("Ternary transitions must be +/- 1")
        w = {1: self.w1, 2: self.w2, 3: self.w3}[c.layer]
        new_w = int(w[c.row, c.col]) + c.delta
        if new_w not in (-1, 0, 1):
            raise ValueError("Illegal transition would leave {-1,0,+1}")
        w[c.row, c.col] = np.int8(new_w)

        if c.layer == 3:
            st.zraw[c.row] += c.delta * int(st.a2[c.col])
            return

        if c.layer == 2:
            old_a2 = int(st.a2[c.row])
            st.raw2[c.row] += c.delta * int(st.a1[c.col])
            new_a2 = int(qrelu8(st.raw2[c.row], self.div2))
            st.a2[c.row] = np.int8(new_a2)
            st.zraw += self.w3[:, c.row].astype(np.int32) * (new_a2 - old_a2)
            return

        if c.layer == 1:
            old_a1 = int(st.a1[c.row])
            st.raw1[c.row] += c.delta * int(st.x[c.col])
            new_a1 = int(qrelu8(st.raw1[c.row], self.div1))
            st.a1[c.row] = np.int8(new_a1)
            da1 = new_a1 - old_a1
            if da1:
                old_a2 = st.a2.astype(np.int32)
                st.raw2 += self.w2[:, c.row].astype(np.int32) * da1
                st.a2 = qrelu8(st.raw2, self.div2)
                st.zraw += self.w3.astype(np.int32) @ (st.a2.astype(np.int32) - old_a2)
            return
        raise AssertionError("Unknown layer")

    def rank_candidates(self, st: SampleState, objective: np.ndarray,
                        limit: int, forbidden: set[tuple[int, int, int]] | None = None
                        ) -> list[Candidate]:
        """Rank all 9,936 ternary edges by exact integer-logit objective delta.

        objective is a 10-element vector of coefficients applied to logits:
          primary:  +z_y       -> objective[y] = +1
          recovery: +(z_y-z_k) -> objective[y]=+1; objective[k]=-1
        Only legal +/-1 moves and strictly positive improvements are returned.
        First find each layer's best candidates, then compare globally.
        """
        if limit <= 0:
            return []
        obj = np.asarray(objective, dtype=np.int32)
        if obj.shape != (N_CLASSES,):
            raise ValueError("Objective must have 10 coefficients")
        forbidden = forbidden or set()
        # A hidden unit's RAW-logit impact, with no CE used for ranking.
        w3_effect = obj @ self.w3.astype(np.int32)  # (24,)
        found: list[Candidate] = []

        def add_top(layer: int, w: np.ndarray, delta: int, score: np.ndarray) -> None:
            valid = (w < 1) if delta == 1 else (w > -1)
            valid = valid & (score > 0)
            if forbidden:
                for lay, r, c in forbidden:
                    if lay == layer:
                        valid[r, c] = False
            coords = np.flatnonzero(valid)
            if coords.size == 0:
                return
            ss = score.ravel()[coords]
            # Stable sorting keeps ties deterministic, no random tie-breaking.
            order = np.argsort(-ss, kind="stable")[:limit]
            rows, cols = np.unravel_index(coords[order], w.shape)
            for idx, r, col in zip(order, rows, cols):
                found.append(Candidate(layer, int(r), int(col), delta, int(ss[idx])))

        # OUTPUT: only changed logit is the destination output neuron.
        for d in (+1, -1):
            s3 = d * obj[:, None] * st.a2.astype(np.int32)[None, :]
            add_top(3, self.w3, d, s3)

        # SECOND HIDDEN: one neuron changes; output contribution is exact.
        for d in (+1, -1):
            new_raw2 = st.raw2[:, None] + d * st.a1.astype(np.int32)[None, :]
            new_a2 = qrelu8(new_raw2, self.div2).astype(np.int32)
            da2 = new_a2 - st.a2.astype(np.int32)[:, None]
            s2 = da2 * w3_effect[:, None]
            add_top(2, self.w2, d, s2)

        # FIRST HIDDEN: one first-hidden neuron changes, requiring an exact
        # downstream delta propagation through every second-hidden neuron.
        w2 = self.w2.astype(np.int32)
        for d in (+1, -1):
            s1 = np.zeros(self.w1.shape, dtype=np.int32)
            for h in range(H1):
                p1_new = st.raw1[h] + d * st.x.astype(np.int32)
                da1 = qrelu8(p1_new, self.div1).astype(np.int32) - int(st.a1[h])
                if not np.any(da1):
                    continue
                p2_new = st.raw2[None, :] + da1[:, None] * w2[:, h][None, :]
                a2_new = qrelu8(p2_new, self.div2).astype(np.int32)
                da2 = a2_new - st.a2.astype(np.int32)[None, :]
                s1[h, :] = da2 @ w3_effect
            add_top(1, self.w1, d, s1)

        # At least the winner of each layer is represented in `found`.
        found.sort(key=lambda c: (-c.score, -c.layer, c.row, c.col, -c.delta))
        return found[:limit]

    def save(self, path: Path, epoch: int, seed: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, w1=self.w1, w2=self.w2, w3=self.w3,
                            div1=np.array(self.div1), div2=np.array(self.div2),
                            logit_div=np.array(self.logit_div),
                            epoch=np.array(epoch), seed=np.array(seed))


def cross_entropy_and_probs(zraw: np.ndarray, label: int, divisor: float):
    logits = zraw.astype(np.float64) / divisor
    s = logits - float(np.max(logits))
    exps = np.exp(s)
    probs = exps / exps.sum()
    loss = float(-s[label] + np.log(exps.sum()))
    return loss, probs


def worst_worsened_class(base_z: np.ndarray, new_z: np.ndarray,
                         base_probs: np.ndarray, correct: int, divisor: float
                         ) -> Optional[int]:
    """Identify the wrong class contributing most to the relative CE increase.

    CE(new) - CE(base) = log(sum_k p_base[k]*exp((dz_k-dz_y)/D)).
    Thus c_k = p_base[k]*expm1((dz_k-dz_y)/D) is the exact per-class
    additive contribution *inside* the log. Not used for candidate ranking.
    """
    dz = (new_z.astype(np.float64) - base_z.astype(np.float64)) / divisor
    rel = dz - dz[correct]
    contrib = base_probs * np.expm1(np.clip(rel, -500, 500))
    contrib[correct] = -np.inf
    k = int(np.argmax(contrib))
    if not (contrib[k] > 0.0):
        return None
    return k


def objective_primary(y: int, zraw: np.ndarray | None = None,
                      mode: str = "correct-logit") -> np.ndarray:
    """The original proposal uses +z_y. Margin is a separately marked control."""
    obj = np.zeros(N_CLASSES, dtype=np.int32)
    obj[y] = 1
    if mode == "margin":
        if zraw is None:
            raise ValueError("margin primary needs current logits")
        wrong_logits = zraw.copy()
        wrong_logits[y] = np.iinfo(np.int32).min
        obj[int(np.argmax(wrong_logits))] = -1
    elif mode != "correct-logit":
        raise ValueError(f"Unknown primary mode: {mode}")
    return obj


def objective_compensation(y: int, wrong: int, mode: str) -> np.ndarray:
    obj = np.zeros(N_CLASSES, dtype=np.int32)
    if mode == "margin":
        obj[y] += 1
    elif mode != "wrong-logit":
        raise ValueError(f"Unknown compensation mode: {mode}")
    obj[wrong] -= 1
    return obj


def optimize_one(model: TernaryMLP, x: np.ndarray, y: int, *,
                 max_updates: int, max_retries: int, max_compensations: int,
                 min_ce_gain: float, target_ce: float, compensation_mode: str,
                 primary_mode: str = "correct-logit",
                 debug_check: bool = False) -> SampleStats:
    st = model.forward_one(x)  # Full Forward exactly once for this sample.
    stats = SampleStats()
    stats.ce_before, _ = cross_entropy_and_probs(st.zraw, y, model.logit_div)
    for _ in range(max_updates):
        base_z = st.zraw.copy()
        base_ce, base_p = cross_entropy_and_probs(base_z, y, model.logit_div)
        if target_ce >= 0.0 and base_ce <= target_ce:
            break
        # Global best of the per-layer correct-class-logit improvement scores.
        primaries = model.rank_candidates(
            st, objective_primary(y, st.zraw, primary_mode), max_retries)
        if not primaries:
            break
        accepted = False
        for primary in primaries:
            stats.primary_attempts += 1
            used = {(primary.layer, primary.row, primary.col)}
            applied = [primary]
            model.update_exact(st, primary)
            ce, _ = cross_entropy_and_probs(st.zraw, y, model.logit_div)
            initial_ce_worse = ce > base_ce + 1e-10
            if initial_ce_worse:
                stats.primary_worse += 1
            if ce >= base_ce - min_ce_gain:
                stats.primary_no_improvement += 1
            compensations = 0
            # Error-driven repair. We do NOT rank candidates by CE.
            while ce >= base_ce - min_ce_gain and compensations < max_compensations:
                wrong = worst_worsened_class(base_z, st.zraw, base_p,
                                              y, model.logit_div)
                if wrong is None:
                    break
                obj = objective_compensation(y, wrong, compensation_mode)
                repairs = model.rank_candidates(st, obj, 1, forbidden=used)
                if not repairs:
                    break
                repair = repairs[0]
                used.add((repair.layer, repair.row, repair.col))
                model.update_exact(st, repair)
                applied.append(repair)
                compensations += 1
                stats.compensation_steps += 1
                ce, _ = cross_entropy_and_probs(st.zraw, y, model.logit_div)
            if ce < base_ce - min_ce_gain:
                # Accept this complete set of transitions.
                stats.successes += 1
                stats.accepted_comps += compensations
                if initial_ce_worse and compensations > 0:
                    stats.repaired_from_worse += 1
                if primary.layer == 1:
                    stats.accept_layer1 += 1
                elif primary.layer == 2:
                    stats.accept_layer2 += 1
                else:
                    stats.accept_layer3 += 1
                accepted = True
                break
            # Revert the entire provisional multi-edge transaction.
            for c in reversed(applied):
                model.update_exact(st, Candidate(c.layer, c.row, c.col,
                                                  -c.delta, -c.score))
            stats.rollbacks += 1
            if not np.array_equal(st.zraw, base_z):
                raise AssertionError("Rollback failed: logits differ")
        if debug_check:
            full = model.forward_one(x)
            if not (np.array_equal(full.raw1, st.raw1)
                    and np.array_equal(full.a1, st.a1)
                    and np.array_equal(full.raw2, st.raw2)
                    and np.array_equal(full.a2, st.a2)
                    and np.array_equal(full.zraw, st.zraw)):
                raise AssertionError("Delta Forward differs from a full Forward")
        if not accepted:
            break
    stats.ce_after, _ = cross_entropy_and_probs(st.zraw, y, model.logit_div)
    if stats.ce_after > stats.ce_before + 1e-10:
        raise AssertionError("Single-sample CE increased after accepted updates")
    return stats


def evaluate(model: TernaryMLP, x: np.ndarray, y: np.ndarray,
             batch_size: int = 512) -> tuple[float, float]:
    total_ce = 0.0
    correct = 0
    for start in range(0, len(y), batch_size):
        a, b = x[start:start+batch_size], y[start:start+batch_size]
        z = model.forward_batch_raw(a).astype(np.float64) / model.logit_div
        z -= np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        logsum = np.log(np.sum(e, axis=1))
        total_ce += float(np.sum(logsum - z[np.arange(len(b)), b.astype(int)]))
        correct += int(np.count_nonzero(np.argmax(z, axis=1) == b))
    return total_ce / len(y), correct / len(y)


def self_test(seed: int = 7) -> None:
    """Test exact deltas, exact scores, exact rollback, and ternary invariants."""
    rng = np.random.default_rng(seed)
    model = TernaryMLP(seed=seed)
    for case in range(12):
        x = rng.integers(0, 128, size=IMAGE_DIM, dtype=np.int8)
        y = int(rng.integers(0, 10))
        st = model.forward_one(x)
        for mode in ("primary", "margin", "wrong-logit"):
            obj = (objective_primary(y) if mode == "primary" else
                   objective_compensation(y, (y+3) % 10, mode))
            ranked = model.rank_candidates(st, obj, 12)
            assert all(c.score > 0 for c in ranked)
            assert all(ranked[i].score >= ranked[i+1].score
                       for i in range(len(ranked)-1))
            for c in ranked[:4]:
                before = st.zraw.copy()
                model.update_exact(st, c)
                fresh = model.forward_one(x)
                assert np.array_equal(fresh.zraw, st.zraw)
                assert np.array_equal(fresh.a1, st.a1)
                assert np.array_equal(fresh.a2, st.a2)
                actual = int(obj @ (st.zraw - before))
                assert actual == c.score, (mode, c, actual)
                model.update_exact(st, Candidate(c.layer, c.row, c.col,
                                                 -c.delta, -c.score))
                assert np.array_equal(st.zraw, before)
        optimize_one(model, x, y, max_updates=3, max_retries=3,
                     max_compensations=3, min_ce_gain=1e-9, target_ce=-1,
                     compensation_mode="margin", debug_check=True)
        for weight in (model.w1, model.w2, model.w3):
            assert np.isin(weight, [-1, 0, 1]).all()
        if case == 0:
            print("Self-test: exact per-layer transition scores match recomputation")
    print("Self-test: PASS (delta Forward, rollback, ternary, CE monotonicity)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("mnist_data"))
    ap.add_argument("--output-dir", type=Path, default=Path("tdt_runs"))
    ap.add_argument("--train-limit", type=int, default=2000,
                    help="0 = use all 60,000 MNIST training examples")
    ap.add_argument("--test-limit", type=int, default=1000,
                    help="0 = use all 10,000 MNIST test examples")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-updates", type=int, default=4,
                    help="Maximum accepted transactions per sample")
    ap.add_argument("--max-retries", type=int, default=3,
                    help="Number of top primary candidates to try on rollback")
    ap.add_argument("--max-compensations", type=int, default=3,
                    help="Maximum wrong-class repair transitions per attempt")
    ap.add_argument("--min-ce-gain", type=float, default=1e-7)
    ap.add_argument("--target-ce", type=float, default=-1.0,
                    help="Optional CE stop threshold; negative disables it")
    ap.add_argument("--primary-objective", choices=["correct-logit", "margin"],
                    default="correct-logit",
                    help="Original +z_y; margin is a diagnostic alternative")
    ap.add_argument("--compensation-mode", choices=["margin", "wrong-logit"],
                    default="margin", help="Recovery objective: z_y-z_k or -z_k")
    ap.add_argument("--div1", type=int, default=16)
    ap.add_argument("--div2", type=int, default=3)
    ap.add_argument("--logit-div", type=float, default=24.0)
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--debug-check", action="store_true",
                    help="Recompute full forward after every transaction for verification")
    ap.add_argument("--self-test", action="store_true",
                    help="Validate exact delta formulas without downloading MNIST")
    args = ap.parse_args()

    if args.self_test:
        self_test(args.seed)
        return
    if any(v < 1 for v in (args.epochs, args.max_updates, args.max_retries)):
        ap.error("epochs, max-updates and max-retries must be >= 1")
    if args.max_compensations < 0 or args.train_limit < 0 or args.test_limit < 0:
        ap.error("compensations and dataset limits must be >= 0")
    if args.min_ce_gain < 0:
        ap.error("min-ce-gain must be >= 0")

    train_x, train_y, test_x, test_y = load_mnist(args.data_dir,
                                                   args.train_limit, args.test_limit)
    model = TernaryMLP(seed=args.seed, div1=args.div1,
                       div2=args.div2, logit_div=args.logit_div)
    rng = np.random.default_rng(args.seed + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "history.csv"
    fields = ["epoch", "train_ce", "train_accuracy", "test_ce", "test_accuracy",
              "accepted", "attempts", "rollbacks", "compensations",
              "accepted_compensations", "primary_worse", "primary_no_improvement",
              "repaired_from_worse", "layer1", "layer2", "layer3",
              "w3_plus_fraction", "w3_row_variance", "seconds"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        tr_ce, tr_acc = evaluate(model, train_x, train_y)
        te_ce, te_acc = evaluate(model, test_x, test_y)
        print(f"Network: {IMAGE_DIM}->{H1}->{H2}->{N_CLASSES}; "
              f"weights={N_PARAMS:,}; ternary=-1,0,+1; ReLU INT8")
        print(f"Data: train={len(train_y):,}, test={len(test_y):,}; "
              f"primary={args.primary_objective}, compensation={args.compensation_mode}")
        print(f"Initial: train CE={tr_ce:.4f} acc={tr_acc:.4f} | "
              f"test CE={te_ce:.4f} acc={te_acc:.4f}", flush=True)
        for epoch in range(1, args.epochs + 1):
            start_time = time.perf_counter()
            order = rng.permutation(len(train_y))
            totals = SampleStats()
            for i, idx in enumerate(order, 1):
                stat = optimize_one(model, train_x[idx], int(train_y[idx]),
                                    max_updates=args.max_updates,
                                    max_retries=args.max_retries,
                                    max_compensations=args.max_compensations,
                                    min_ce_gain=args.min_ce_gain,
                                    target_ce=args.target_ce,
                                    compensation_mode=args.compensation_mode,
                                    primary_mode=args.primary_objective,
                                    debug_check=args.debug_check)
                for key in ("successes", "primary_attempts", "compensation_steps",
                            "rollbacks", "accepted_comps", "primary_worse",
                            "primary_no_improvement", "repaired_from_worse",
                            "accept_layer1",
                            "accept_layer2", "accept_layer3"):
                    setattr(totals, key, getattr(totals, key) + getattr(stat, key))
                if args.log_interval and (i % args.log_interval == 0 or i == len(order)):
                    elapsed = time.perf_counter() - start_time
                    print(f"epoch={epoch} {i}/{len(order)} "
                          f"accepted={totals.successes} rollbacks={totals.rollbacks} "
                          f"comp={totals.compensation_steps} "
                          f"rate={i/max(elapsed,1e-9):.1f} samples/s", flush=True)
            tr_ce, tr_acc = evaluate(model, train_x, train_y)
            te_ce, te_acc = evaluate(model, test_x, test_y)
            sec = time.perf_counter() - start_time
            row = {"epoch": epoch, "train_ce": tr_ce, "train_accuracy": tr_acc,
                   "test_ce": te_ce, "test_accuracy": te_acc,
                   "accepted": totals.successes, "attempts": totals.primary_attempts,
                   "rollbacks": totals.rollbacks,
                   "compensations": totals.compensation_steps,
                   "accepted_compensations": totals.accepted_comps,
                   "primary_worse": totals.primary_worse,
                   "primary_no_improvement": totals.primary_no_improvement,
                   "repaired_from_worse": totals.repaired_from_worse,
                   "w3_plus_fraction": float(np.mean(model.w3 == 1)),
                   "w3_row_variance": float(np.mean(np.var(model.w3.astype(float), axis=0))),
                   "layer1": totals.accept_layer1, "layer2": totals.accept_layer2,
                   "layer3": totals.accept_layer3, "seconds": sec}
            writer.writerow(row)
            f.flush()
            model.save(args.output_dir / f"ternary_epoch_{epoch:02d}.npz", epoch, args.seed)
            if float(np.mean(model.w3 == 1)) > 0.90:
                print("WARNING: >90% of output weights are +1. "
                      "Output-head saturation / class collapse is possible.", flush=True)
            print(f"Epoch {epoch}: train CE={tr_ce:.4f} acc={tr_acc:.4f} "
                  f"test CE={te_ce:.4f} acc={te_acc:.4f} "
                  f"w3_plus={np.mean(model.w3 == 1):.3f} "
                  f"recovered={totals.repaired_from_worse}/{totals.primary_worse} "
                  f"chosen(L1,L2,L3)={totals.accept_layer1},"
                  f"{totals.accept_layer2},{totals.accept_layer3} "
                  f"time={sec:.1f}s", flush=True)
    print(f"Saved: {csv_path} and ternary_epoch_XX.npz")


if __name__ == "__main__":
    main()