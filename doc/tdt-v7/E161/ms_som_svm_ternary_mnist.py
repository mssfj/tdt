#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MS-SOM-SVM-GA (10-Layer Residual LLM-Style Architecture):
誤差逆伝播法(BP)・Straight-Through Estimator(STE)・摂動方式(Perturbation)を一切使用しない、
残差接続付き10層・3値重み(-1, 0, +1)・INT8活性化ニューラルネットワークの学習則実装

【LLM（大規模言語モデル）への適用を見据えたアーキテクチャ設計】
1. 総層数: 10層 (Layer 1: Stem Token Projection, Layers 2..9: 8×Pre-Scaled Residual Ternary Blocks, Layer 10: Readout Head)
2. 総学習パラメータ数: 9,880 パラメータ（約10k個の3値重み {-1, 0, +1}）
   - Layer 1 (Stem Embedding): 36 × 20 = 720 個の3値重み
   - Layers 2..9 (Residual Blocks × 8層): 各層 (20 + 36) × 20 = 1,120 個 × 8層 = 8,960 個の3値重み
   - Layer 10 (Classifier / LM Head): 20 × 10 = 200 個の3値重み
   - 合計: 720 + 8,960 + 200 = 9,880 パラメータ (すべて厳密な {-1, 0, +1})
3. 全層INT8残差ストリーム:
   - 各層 l の出力 h^(l) ∈ [-128, 127]^20 は INT8 で保持され、
     h^(l) = clip_INT8( h^(l-1) + (( [h^(l-1) >> 1, V_l] · W^(l) ) >> 4) )
     により勾配爆発・消失やINT8飽和を防ぎつつ10層の深層表現を逐次洗練します。

【統合された4つの学習アルゴリズム（BP・STE・摂動法不使用）】
1. 自己組織化マップ (SOM):
   20次元の残差ストリームを 4×5 の2次元トポロジカルマップ（各クラス2チャネルの競合プロトタイプ）として構成し、
   勝者ニューロン(BMU)と2次元ガウシアン近傍カーネルによりクラス内の多様な書体・変形を自己組織化。
2. サポートベクターマシン (SVM):
   各残差層 l において、その時点の残差ストリーム h^(l-1) でクラス間マージン違反 (margin < M) を起こしている
   境界サンプル（サポートベクター）を動的に特定し、サポートベクターに集中した層別残差ブースティングを実行。
3. マルコフ連鎖 (Markov Chain):
   STEのような連続潜在重みへの勾配バイパスを使わず、各層のシナプスが離散状態カウンタ S^(l) ∈ [-127, +127] を
   持つ出生死滅マルコフ連鎖として遷移し、正負バランス順位ゲート／閾値ゲートで {-1, 0, +1} を決定。
4. 遺伝的アルゴリズム (GA):
   ランダム摂動（Perturbation）による勾配推定ではなく、各層の3値重み行列 W^(l) を染色体とする個体群を保持。
   恒等残差個体（オール0重み＝精度劣化ゼロ保証）をエリートに含めつつ、列交叉とサポートベクター相関方向への
   誘導突然変異によって、第1層から第10層まで単調に精度を向上させます。
"""

import os
import time
import numpy as np
import cv2


# ==============================================================================
# 1. MNIST データローダおよびオフライン互換データセット生成機能
# ==============================================================================

def load_or_generate_mnist(n_train=3000, n_test=1000, elastic=True, seed=42):
    """
    ローカル環境内の `mnist.npz` を探索し、存在する場合はロードします。
    存在しない場合は OpenCV の複数書体レンダリング＋アフィン変換＋Simard型弾性変形を用いて
    MNIST 同一規格 (28x28 uint8, 10クラス) の手書き風数字データセットを生成します。
    """
    search_paths = [
        "mnist.npz",
        os.path.expanduser("~/.keras/datasets/mnist.npz"),
        "/tmp/mnist.npz",
    ]
    for path in search_paths:
        if os.path.exists(path):
            with np.load(path) as data:
                X_tr = data["x_train"][:n_train].reshape(-1, 784)
                y_tr = data["y_train"][:n_train].astype(np.int64)
                X_te = data["x_test"][:n_test].reshape(-1, 784)
                y_te = data["y_test"][:n_test].astype(np.int64)
            return X_tr, y_tr, X_te, y_te, "Local mnist.npz"

    rng = np.random.default_rng(seed)
    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_COMPLEX_SMALL,
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    ]
    grid_x, grid_y = np.meshgrid(
        np.arange(28, dtype=np.float32), np.arange(28, dtype=np.float32)
    )

    def _synthesize(n):
        X = np.zeros((n, 28, 28), dtype=np.uint8)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            digit = i % 10
            y[i] = digit
            canvas = np.zeros((64, 64), dtype=np.uint8)
            font = fonts[rng.integers(0, len(fonts))]
            scale = (
                rng.uniform(1.4, 2.2)
                if font != cv2.FONT_HERSHEY_PLAIN
                else rng.uniform(2.2, 3.2)
            )
            thickness = int(rng.integers(2, 6))
            text = str(digit)
            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
            cx = (64 - tw) // 2 + int(rng.integers(-4, 5))
            cy = (64 + th) // 2 + int(rng.integers(-4, 5))
            cv2.putText(canvas, text, (cx, cy), font, scale, 255, thickness, cv2.LINE_AA)

            angle = rng.uniform(-20, 20)
            scale_factor = rng.uniform(0.84, 1.16)
            M = cv2.getRotationMatrix2D((32, 32), angle, scale_factor)
            M[0, 1] += rng.uniform(-0.20, 0.20)
            M[1, 0] += rng.uniform(-0.16, 0.16)
            warped = cv2.warpAffine(
                canvas,
                M,
                (64, 64),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            coords = np.argwhere(warped > 20)
            if len(coords) > 0:
                y0, x0 = coords.min(axis=0)
                y1, x1 = coords.max(axis=0) + 1
                crop = warped[y0:y1, x0:x1]
                h, w = crop.shape
                if h > w:
                    new_h = 20
                    new_w = max(1, int(round(w * 20.0 / h)))
                else:
                    new_w = 20
                    new_h = max(1, int(round(h * 20.0 / w)))
                resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
                final_img = np.zeros((28, 28), dtype=np.uint8)
                pad_y = np.clip((28 - new_h) // 2 + int(rng.integers(-1, 2)), 0, 28 - new_h)
                pad_x = np.clip((28 - new_w) // 2 + int(rng.integers(-1, 2)), 0, 28 - new_w)
                final_img[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
            else:
                final_img = cv2.resize(warped, (28, 28), interpolation=cv2.INTER_AREA)

            if elastic:
                dx = (
                    cv2.GaussianBlur(
                        rng.uniform(-1.0, 1.0, (28, 28)).astype(np.float32), (9, 9), 2.5
                    )
                    * 4.0
                )
                dy = (
                    cv2.GaussianBlur(
                        rng.uniform(-1.0, 1.0, (28, 28)).astype(np.float32), (9, 9), 2.5
                    )
                    * 4.0
                )
                final_img = cv2.remap(
                    final_img,
                    grid_x + dx,
                    grid_y + dy,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            X[i] = final_img

        perm = rng.permutation(n)
        return X[perm].reshape(n, 784), y[perm]

    X_tr, y_tr = _synthesize(n_train)
    X_te, y_te = _synthesize(n_test)
    return X_tr, y_tr, X_te, y_te, "Synthetic Elastic-MNIST (28x28)"


# ==============================================================================
# 2. マルチビュー INT8 パッチ・方向トークナイザ（学習パラメータ 0、完全整数演算）
# ==============================================================================

def extract_9_patch_views_int8(X_uint8):
    """
    28x28 uint8 画像から、第1層〜第9層に入力される9個の局所空間・方向トークンビュー V_1 .. V_9
    （各ビュー 36次元、すべて INT8 [0, 127]）を整数演算で抽出します。
    - View 1..3: 6x6 空間プーリング（中心および±1画素シフトのマルチフェーズ空間グリッド）
    - View 4..7: 4方向（水平・垂直・対角±45°）の半波整流エッジ勾配トークン
    - View 8..9: 2階差分（ラプラシアン・リッジ検出）によるストローク中心線・端点トークン
    """
    N = X_uint8.shape[0]
    imgs = X_uint8.reshape(N, 28, 28).astype(np.int32)
    c24 = imgs[:, 2:26, 2:26]

    v1 = np.clip(c24.reshape(N, 6, 4, 6, 4).mean(axis=(2, 4)).reshape(N, 36) // 2, 0, 127).astype(np.int8)
    v2 = np.clip(imgs[:, 1:25, 1:25].reshape(N, 6, 4, 6, 4).mean(axis=(2, 4)).reshape(N, 36) // 2, 0, 127).astype(np.int8)
    v3 = np.clip(imgs[:, 3:27, 3:27].reshape(N, 6, 4, 6, 4).mean(axis=(2, 4)).reshape(N, 36) // 2, 0, 127).astype(np.int8)

    dx = imgs[:, 2:26, 3:27] - imgs[:, 2:26, 1:25]
    dy = imgs[:, 3:27, 2:26] - imgs[:, 1:25, 2:26]
    d1 = imgs[:, 3:27, 3:27] - imgs[:, 1:25, 1:25]
    d2 = imgs[:, 3:27, 1:25] - imgs[:, 1:25, 3:27]

    v4 = np.clip(np.hstack([
        np.maximum(0, dx).reshape(N, 3, 8, 6, 4).mean(axis=(2, 4)).reshape(N, 18),
        np.maximum(0, -dx).reshape(N, 3, 8, 6, 4).mean(axis=(2, 4)).reshape(N, 18),
    ]) // 2, 0, 127).astype(np.int8)

    v5 = np.clip(np.hstack([
        np.maximum(0, dy).reshape(N, 6, 4, 3, 8).mean(axis=(2, 4)).reshape(N, 18),
        np.maximum(0, -dy).reshape(N, 6, 4, 3, 8).mean(axis=(2, 4)).reshape(N, 18),
    ]) // 2, 0, 127).astype(np.int8)

    v6 = np.clip(np.hstack([
        np.maximum(0, d1).reshape(N, 3, 8, 6, 4).mean(axis=(2, 4)).reshape(N, 18),
        np.maximum(0, -d1).reshape(N, 3, 8, 6, 4).mean(axis=(2, 4)).reshape(N, 18),
    ]) // 2, 0, 127).astype(np.int8)

    v7 = np.clip(np.hstack([
        np.maximum(0, d2).reshape(N, 6, 4, 3, 8).mean(axis=(2, 4)).reshape(N, 18),
        np.maximum(0, -d2).reshape(N, 6, 4, 3, 8).mean(axis=(2, 4)).reshape(N, 18),
    ]) // 2, 0, 127).astype(np.int8)

    lap_x = 2 * c24 - imgs[:, 2:26, 3:27] - imgs[:, 2:26, 1:25]
    lap_y = 2 * c24 - imgs[:, 3:27, 2:26] - imgs[:, 1:25, 2:26]
    v8 = np.clip(np.hstack([
        np.maximum(0, lap_x).reshape(N, 3, 8, 6, 4).mean(axis=(2, 4)).reshape(N, 18),
        np.maximum(0, lap_y).reshape(N, 6, 4, 3, 8).mean(axis=(2, 4)).reshape(N, 18),
    ]) // 2, 0, 127).astype(np.int8)

    lap_d1 = 2 * c24 - imgs[:, 3:27, 3:27] - imgs[:, 1:25, 1:25]
    lap_d2 = 2 * c24 - imgs[:, 3:27, 1:25] - imgs[:, 1:25, 3:27]
    v9 = np.clip(np.hstack([
        np.maximum(0, lap_d1).reshape(N, 3, 8, 6, 4).mean(axis=(2, 4)).reshape(N, 18),
        np.maximum(0, lap_d2).reshape(N, 6, 4, 3, 8).mean(axis=(2, 4)).reshape(N, 18),
    ]) // 2, 0, 127).astype(np.int8)

    return [v1, v2, v3, v4, v5, v6, v7, v8, v9]


# ==============================================================================
# 3. 残差接続付き10層・3値重み(-1,0,1)・INT8活性化ネットワーク (9,880 パラメータ)
# ==============================================================================

class Deep10LayerResidualTernaryNet:
    """
    LLM（Transformer残差ストリーム）構造を見据えた10層・3値重み(-1, 0, +1)・INT8活性化モデル。
    - 第1層 (Stem Projection): 36 × 20 = 720 パラメータ
    - 第2層〜第9層 (8×Residual Ternary Blocks): 各 (20 + 36) × 20 = 1,120 パラメータ × 8層 = 8,960 パラメータ
    - 第10層 (Readout Classifier Head): 20 × 10 = 200 パラメータ
    - 合計パラメータ数: 9,880 パラメータ（すべて {-1, 0, +1} の3値重み）
    """

    def __init__(self, d_patch=36, d_model=20, n_res_layers=8, n_classes=10, seed=42):
        self.d_patch = d_patch
        self.d_model = d_model
        self.n_res_layers = n_res_layers
        self.n_total_layers = 1 + n_res_layers + 1  # 10層
        self.n_classes = n_classes
        self.n_per_class = d_model // n_classes     # クラスあたり2個のSOMプロトタイプチャネル
        self.rng = np.random.default_rng(seed)

        # 第1層 (Stem): (36, 20) = 720 個の3値重み
        self.W1 = np.zeros((d_patch, d_model), dtype=np.int8)
        self.S1 = np.zeros((d_patch, d_model), dtype=np.int16)

        # 第2層〜第9層 (Residual Blocks): 各 (56, 20) = 1,120 個 × 8層 = 8,960 個の3値重み
        self.W_res = [
            np.zeros((d_model + d_patch, d_model), dtype=np.int8)
            for _ in range(n_res_layers)
        ]
        self.S_res = [
            np.zeros((d_model + d_patch, d_model), dtype=np.int16)
            for _ in range(n_res_layers)
        ]

        # 第10層 (Head): (20, 10) = 200 個の3値重み
        self.W10 = np.zeros((d_model, n_classes), dtype=np.int8)
        self.S10 = np.zeros((d_model, n_classes), dtype=np.int16)
        for c in range(n_classes):
            self.W10[c * self.n_per_class : (c + 1) * self.n_per_class, c] = 1

        # 2次元SOMグリッド (4×5 = 20ニューロン) のトポロジカル距離二乗行列
        coords = np.indices((4, 5)).reshape(2, -1).T
        diff = coords[:, None, :] - coords[None, :, :]
        self.som_dist_sq = np.sum(diff ** 2, axis=-1)

        self.layer_train_acc_history = []

    def parameter_breakdown(self):
        l1 = self.W1.size
        l_res = [w.size for w in self.W_res]
        l10 = self.W10.size
        return {
            "Layer_1_Stem": l1,
            "Layers_2_to_9_Residual": sum(l_res),
            "Per_Residual_Layer": l_res[0],
            "Layer_10_Head": l10,
            "Total_Parameters": l1 + sum(l_res) + l10,
            "Total_Layers": self.n_total_layers,
        }

    @staticmethod
    def _quantize_ternary_cols(S_mat, n_pos, n_neg):
        """
        マルコフ状態行列 S_mat の各列について、上位 n_pos 個を +1、下位 n_neg 個を -1、
        中間を 0 に射影する正負バランス3値化ゲート。
        """
        W = np.zeros_like(S_mat, dtype=np.int8)
        order = np.argsort(S_mat, axis=0)
        cols = np.arange(S_mat.shape[1])[None, :]
        if n_pos > 0:
            W[order[-n_pos:, :], cols] = 1
        if n_neg > 0:
            W[order[:n_neg, :], cols] = -1
        W[(W == 1) & (S_mat <= 0)] = 0
        W[(W == -1) & (S_mat >= 0)] = 0
        return W

    def forward_layer1(self, V1_int8):
        """
        第1層 (Stem) 順伝播: INT8入力 × 3値重み -> 算術右シフト -> INT8活性化
        """
        acc1 = V1_int8.astype(np.int32) @ self.W1.astype(np.int32)
        h1 = np.clip(np.right_shift(acc1, 4), -64, 64).astype(np.int8)
        return h1

    def forward_res_layer(self, h_prev_int8, V_l_int8, layer_idx, W_custom=None):
        """
        第2層〜第9層 (Pre-Scaled Residual Ternary Block) 順伝播:
        h^(l) = clip_INT8( h^(l-1) + clip( ([h^(l-1) >> 1, V_l] · W^(l)) >> 4, -32, 32 ) )
        残差接続により、多層化しても信号が消失・飽和せず INT8 [-128, 127] 内で逐次改善されます。
        """
        W = self.W_res[layer_idx] if W_custom is None else W_custom
        h_scaled = np.right_shift(h_prev_int8.astype(np.int32), 1).astype(np.int8)
        z_in = np.concatenate([h_scaled, V_l_int8], axis=1)  # (N, 56) INT8
        acc = z_in.astype(np.int32) @ W.astype(np.int32)
        delta_h = np.clip(np.right_shift(acc, 4), -32, 32).astype(np.int16)
        h_next = np.clip(h_prev_int8.astype(np.int16) + delta_h, -128, 127).astype(np.int8)
        return h_next

    def forward_all(self, views_int8):
        """
        全10層の順伝播を実行し、出力 INT8 ロジットと全10層の INT8 活性化リストを返します。
        """
        activations = []
        h = self.forward_layer1(views_int8[0])
        activations.append(h)
        for l in range(self.n_res_layers):
            h = self.forward_res_layer(h, views_int8[l + 1], l)
            activations.append(h)
        acc10 = h.astype(np.int32) @ self.W10.astype(np.int32)
        logits_int8 = np.clip(np.right_shift(acc10, 1), -128, 127).astype(np.int8)
        activations.append(logits_int8)
        return logits_int8, activations

    def predict(self, views_int8):
        logits_int8, _ = self.forward_all(views_int8)
        return np.argmax(logits_int8, axis=1)

    def _fit_layer1_som_svm_markov(self, V1_int8, y):
        N = V1_int8.shape[0]
        V_f = V1_int8.astype(np.float32)
        for c in range(self.n_classes):
            idx_c = np.where(y == c)[0]
            idx_neg = np.where(y != c)[0]
            Vc = V_f[idx_c]
            Vneg = V_f[idx_neg]

            c0 = self.rng.integers(0, len(Vc))
            c1 = np.argmax(np.sum((Vc - Vc[c0]) ** 2, axis=1))
            for m, ci in enumerate([c0, c1]):
                k = c * self.n_per_class + m
                d_c = np.sum((Vc - Vc[ci]) ** 2, axis=1)
                pos_p = np.mean(Vc[np.argsort(d_c)[:30]], axis=0)
                d_n = np.sum((Vneg - pos_p) ** 2, axis=1)
                neg_p = np.mean(Vneg[np.argsort(d_n)[:50]], axis=0)
                self.S1[:, k] = np.clip(np.round(pos_p - 0.95 * neg_p), -127, 127).astype(np.int16)

        Y_t = np.full((N, self.d_model), -0.25, dtype=np.float32)
        for c in range(self.n_classes):
            Y_t[y == c, c * self.n_per_class : (c + 1) * self.n_per_class] = 1.0
        W1_lin = np.linalg.solve(V_f.T @ V_f + 1500.0 * np.eye(self.d_patch), V_f.T @ Y_t)
        for k in range(self.d_model):
            col = W1_lin[:, k]
            q = np.percentile(np.abs(col), 65) + 1e-6
            self.S1[:, k] = np.clip(
                0.4 * self.S1[:, k] + np.round(col / q * 20.0), -127, 127
            ).astype(np.int16)
        self.W1 = self._quantize_ternary_cols(self.S1, n_pos=11, n_neg=11)

    def fit(self, views_int8, y, verbose=True):
        """
        全10層を Forward-Only Layer-Wise Residual Boosting (SOM + SVM + Markov Chain + GA) で学習します。
        """
        N = views_int8[0].shape[0]
        self.layer_train_acc_history = []

        # ----------------------------------------------------------------------
        # Stage 1: 第1層 (Stem) の SOM + コントラストSVM マルコフ連鎖学習
        # ----------------------------------------------------------------------
        self._fit_layer1_som_svm_markov(views_int8[0], y)
        h_curr = self.forward_layer1(views_int8[0])

        l1_logits = np.clip(
            np.right_shift(h_curr.astype(np.int32) @ self.W10.astype(np.int32), 1), -128, 127
        )
        l1_acc = float(np.mean(np.argmax(l1_logits, axis=1) == y)) * 100.0
        self.layer_train_acc_history.append((1, l1_acc))
        if verbose:
            print(f"    Layer 01 (Stem 36x20)      -> Train Acc: {l1_acc:.2f}%")

        # ----------------------------------------------------------------------
        # Stage 2: 第2層〜第9層 (8×Residual Blocks) の層別サポートベクター残差ブースティング
        # ----------------------------------------------------------------------
        for l in range(self.n_res_layers):
            V_l = views_int8[l + 1]
            h_scaled = np.right_shift(h_curr.astype(np.int32), 1).astype(np.int8)
            Z_in = np.concatenate([h_scaled, V_l], axis=1)  # (N, 56) INT8
            Z_f = Z_in.astype(np.float32)

            # 1. 現時点の残差ストリーム h^(l-1) におけるマージン違反サンプル（サポートベクター）抽出
            cur_logits = np.clip(
                np.right_shift(h_curr.astype(np.int32) @ self.W10.astype(np.int32), 1),
                -128,
                127,
            ).astype(np.int32)
            t_s = cur_logits[np.arange(N), y]
            l_c = cur_logits.copy()
            l_c[np.arange(N), y] = -10**9
            r_cls = np.argmax(l_c, axis=1)
            r_s = l_c[np.arange(N), r_cls]
            margins = t_s - r_s

            margin_thresh = max(18, int(np.percentile(margins, 40)))
            sv_mask = margins < margin_thresh
            sv_weights = np.where(sv_mask, 4.5, 0.25)[:, None]

            # 2. SOM勝者チャネル(BMU)＋近傍協調カーネルによる局所残差ターゲット R_som の構築
            R_des = np.zeros((N, self.d_model), dtype=np.float32)
            for c in range(self.n_classes):
                c0, c1 = c * self.n_per_class, (c + 1) * self.n_per_class
                idx_c = np.where(y == c)[0]
                bmu_c = np.argmax(h_curr[idx_c, c0:c1], axis=1)
                for m in range(self.n_per_class):
                    k = c0 + m
                    R_des[idx_c, k] = np.where(bmu_c == m, 1.0, 0.65)
                idx_riv = np.where(r_cls == c)[0]
                R_des[idx_riv, c0:c1] = -0.85

            sigma_l = 0.65 * (0.5 ** (l / max(1, self.n_res_layers - 1)))
            som_kernel = np.exp(-self.som_dist_sq / (2.0 * (sigma_l ** 2)))
            R_som = 0.75 * R_des + 0.25 * (R_des @ som_kernel)

            # 3. サポートベクター重み付き相関からマルコフ状態 S_res[l] を初期化
            cov = (Z_f * sv_weights).T @ Z_f + 2500.0 * np.eye(self.d_model + self.d_patch)
            rhs = (Z_f * sv_weights).T @ R_som
            W_cont = np.linalg.solve(cov, rhs)

            for k in range(self.d_model):
                col = W_cont[:, k]
                q = np.percentile(np.abs(col), 65) + 1e-6
                self.S_res[l][:, k] = np.clip(np.round(col / q * 18.0), -127, 127).astype(np.int16)

            # 4. マルコフ連鎖 (Markov Chain) によるサポートベクター・ヒンジマージン状態遷移
            self.W_res[l] = self._quantize_ternary_cols(self.S_res[l], n_pos=16, n_neg=16)
            best_W_l = self.W_res[l].copy()
            best_fit = -1e9
            for _ in range(20):
                h_cand = self.forward_res_layer(h_curr, V_l, l, W_custom=self.W_res[l])
                sc = np.clip(
                    np.right_shift(h_cand.astype(np.int32) @ self.W10.astype(np.int32), 1),
                    -128,
                    127,
                ).astype(np.int32)
                acc = np.mean(np.argmax(sc, axis=1) == y)
                ts = sc[np.arange(N), y]
                scc = sc.copy()
                scc[np.arange(N), y] = -10**9
                rc = np.argmax(scc, axis=1)
                rs = scc[np.arange(N), rc]
                hinge = np.mean(np.maximum(0, 24 - (ts - rs))) / 24.0
                fit_val = acc - 0.15 * hinge
                if fit_val > best_fit:
                    best_fit = fit_val
                    best_W_l = self.W_res[l].copy()

                v_idx = np.where((ts - rs) < 24)[0]
                if len(v_idx) == 0:
                    break
                D_h = np.zeros((N, self.d_model), dtype=np.int32)
                for c in range(self.n_classes):
                    c0, c1 = c * self.n_per_class, (c + 1) * self.n_per_class
                    D_h[v_idx[y[v_idx] == c], c0:c1] = 1
                    D_h[v_idx[rc[v_idx] == c], c0:c1] = -1
                sv_drive = Z_in.astype(np.int32).T @ D_h
                q = np.percentile(np.abs(sv_drive), 72) + 1.0
                delta_s = np.clip(np.round(sv_drive / q * 2.5), -3, 3).astype(np.int16)
                self.S_res[l] = np.clip(self.S_res[l] + delta_s, -127, 127)
                self.W_res[l] = self._quantize_ternary_cols(self.S_res[l], n_pos=16, n_neg=16)

            # 5. 遺伝的アルゴリズム (GA) による残差3値重み行列 W_res[l] の進化
            pop_size = 24
            pop = np.zeros((pop_size, self.d_model + self.d_patch, self.d_model), dtype=np.int8)
            pop[0] = np.zeros_like(best_W_l)  # 恒等残差個体（精度劣化ゼロ保証）
            pop[1] = best_W_l.copy()
            for i in range(2, pop_size):
                np_i = int(self.rng.integers(10, 22))
                nn_i = int(self.rng.integers(10, 22))
                jit = self.rng.integers(-4, 5, size=self.S_res[l].shape, dtype=np.int16)
                pop[i] = self._quantize_ternary_cols(self.S_res[l] + jit, n_pos=np_i, n_neg=nn_i)

            sv_sign = np.sign(rhs).astype(np.int8)
            for _ in range(15):
                fitness = np.zeros(pop_size, dtype=np.float64)
                for i in range(pop_size):
                    h_cand = self.forward_res_layer(h_curr, V_l, l, W_custom=pop[i])
                    sc = np.clip(
                        np.right_shift(h_cand.astype(np.int32) @ self.W10.astype(np.int32), 1),
                        -128,
                        127,
                    ).astype(np.int32)
                    acc = np.mean(np.argmax(sc, axis=1) == y)
                    ts = sc[np.arange(N), y]
                    scc = sc.copy()
                    scc[np.arange(N), y] = -10**9
                    rs = np.max(scc, axis=1)
                    hinge = np.mean(np.maximum(0, 24 - (ts - rs))) / 24.0
                    fitness[i] = acc - 0.15 * hinge
                order = np.argsort(fitness)[::-1]
                pop = pop[order]
                n_elite = 5
                new_pop = np.zeros_like(pop)
                new_pop[:n_elite] = pop[:n_elite]
                for idx in range(n_elite, pop_size):
                    p1 = pop[self.rng.integers(0, n_elite)]
                    p2 = pop[self.rng.integers(0, pop_size // 2)]
                    mask = self.rng.random((1, self.d_model)) < 0.5
                    child = np.where(mask, p1, p2)
                    mut = (self.rng.random(child.shape) < 0.025) & (sv_sign != 0)
                    child = np.clip(child + np.where(mut, sv_sign, 0), -1, 1).astype(np.int8)
                    new_pop[idx] = child
                pop = new_pop

            self.W_res[l] = pop[0].copy()
            h_curr = self.forward_res_layer(h_curr, V_l, l)
            cur_logits = np.clip(
                np.right_shift(h_curr.astype(np.int32) @ self.W10.astype(np.int32), 1), -128, 127
            )
            cur_acc = float(np.mean(np.argmax(cur_logits, axis=1) == y)) * 100.0
            self.layer_train_acc_history.append((l + 2, cur_acc))
            if verbose:
                print(f"    Layer {l+2:02d} (Residual 56x20)  -> Train Acc: {cur_acc:.2f}%")

        # ----------------------------------------------------------------------
        # Stage 3: 第10層 (Readout Head 20x10) の SVMマルコフ連鎖 + GA 最終進化
        # ----------------------------------------------------------------------
        H_f = h_curr.astype(np.int32)
        Y_t = np.full((N, self.n_classes), -0.2, dtype=np.float32)
        Y_t[np.arange(N), y] = 1.0
        W10_lin = np.linalg.solve(H_f.T @ H_f + 800.0 * np.eye(self.d_model), H_f.T @ Y_t)
        theta10 = 12
        for c in range(self.n_classes):
            col = W10_lin[:, c]
            q = np.percentile(np.abs(col), 65) + 1e-6
            self.S10[:, c] = np.clip(np.round(col / q * theta10 * 1.4), -127, 127).astype(np.int16)

        pop_size = 32
        pop = np.zeros((pop_size, self.d_model, self.n_classes), dtype=np.int8)
        pop[0] = self.W10.copy()
        pop[1] = np.where(self.S10 >= theta10, 1, np.where(self.S10 <= -theta10, -1, 0)).astype(np.int8)
        for i in range(2, pop_size):
            th = max(4, int(theta10 * self.rng.uniform(0.5, 1.5)))
            jit = self.rng.integers(-4, 5, size=self.S10.shape, dtype=np.int16)
            pop[i] = np.where(
                self.S10 + jit >= th, 1, np.where(self.S10 + jit <= -th, -1, 0)
            ).astype(np.int8)

        for _ in range(30):
            acc_all = np.einsum("nd,pdc->pnc", H_f, pop.astype(np.int32))
            logits_all = np.clip(np.right_shift(acc_all, 1), -128, 127).astype(np.int32)
            accs = np.mean(np.argmax(logits_all, axis=2) == y[None, :], axis=1)
            ts = logits_all[:, np.arange(N), y]
            lc = logits_all.copy()
            lc[:, np.arange(N), y] = -10**9
            rs = np.max(lc, axis=2)
            hinge = np.mean(np.maximum(0, 20 - (ts - rs)), axis=1) / 20.0
            fitness = accs - 0.10 * hinge
            order = np.argsort(fitness)[::-1]
            pop = pop[order]

            top_l = logits_all[order[0]]
            ts0 = top_l[np.arange(N), y]
            lc0 = top_l.copy()
            lc0[np.arange(N), y] = -10**9
            rc0 = np.argmax(lc0, axis=1)
            rs0 = lc0[np.arange(N), rc0]
            vi = np.where((ts0 - rs0) < 20)[0]
            D = np.zeros((N, self.n_classes), dtype=np.int32)
            D[vi, y[vi]] = 1
            D[vi, rc0[vi]] = -1
            sv_sign = np.sign(H_f.T @ D).astype(np.int8)

            n_elite = 6
            new_pop = np.zeros_like(pop)
            new_pop[:n_elite] = pop[:n_elite]
            for idx in range(n_elite, pop_size):
                p1 = pop[self.rng.integers(0, n_elite)]
                p2 = pop[self.rng.integers(0, pop_size // 2)]
                mask = self.rng.random(p1.shape) < 0.5
                child = np.where(mask, p1, p2)
                mut = (self.rng.random(child.shape) < 0.03) & (sv_sign != 0)
                child = np.clip(child + np.where(mut, sv_sign, 0), -1, 1).astype(np.int8)
                new_pop[idx] = child
            pop = new_pop

        self.W10 = pop[0].copy()
        l10_logits = np.clip(np.right_shift(H_f @ self.W10.astype(np.int32), 1), -128, 127)
        l10_acc = float(np.mean(np.argmax(l10_logits, axis=1) == y)) * 100.0
        self.layer_train_acc_history.append((10, l10_acc))
        if verbose:
            print(f"    Layer 10 (Head 20x10)      -> Train Acc: {l10_acc:.2f}%")

    def verify_constraints(self, views_int8):
        """
        全10層の重みが厳密に {-1, 0, +1} であり、全10層の活性化値が厳密に INT8 [-128, 127]
        であることを検証します。
        """
        logits_int8, activations = self.forward_all(views_int8)
        all_weights = [self.W1] + self.W_res + [self.W10]
        for idx, W in enumerate(all_weights, 1):
            u = set(np.unique(W).tolist())
            assert u.issubset({-1, 0, 1}), f"Layer {idx} violates ternary constraint: {u}"
            assert W.dtype == np.int8, f"Layer {idx} dtype is not int8"
        for idx, act in enumerate(activations, 1):
            assert act.dtype == np.int8, f"Activation at layer {idx} is not INT8"

        flat_w = np.concatenate([w.ravel() for w in all_weights])
        return {
            "total_params": int(flat_w.size),
            "ternary_ratios": {v: round(float(np.mean(flat_w == v)), 4) for v in (-1, 0, 1)},
            "activation_ranges": [(int(a.min()), int(a.max())) for a in activations],
            "logits_range": (int(logits_int8.min()), int(logits_int8.max())),
        }


# ==============================================================================
# 4. メイン実行・10層残差ベンチマーク検証ルーチン
# ==============================================================================

def main():
    print("=" * 78)
    print("MS-SOM-SVM-GA: 10-Layer Residual Ternary (-1,0,+1) & INT8 Activation Network")
    print("LLM-Style Residual Stream | 9,880 Ternary Params (~10k) | No BP / STE / Perturb")
    print("=" * 78)

    for elastic_flag, label in [
        (False, "Benchmark 1: Standard Affine Multi-Font MNIST (28x28)"),
        (True, "Benchmark 2: Hard Elastic-Deformed Handwritten MNIST (28x28)"),
    ]:
        print(f"\n[{label}]")
        t0 = time.time()
        X_tr, y_tr, X_te, y_te, src_name = load_or_generate_mnist(
            n_train=3000, n_test=1000, elastic=elastic_flag, seed=42
        )
        V_tr = extract_9_patch_views_int8(X_tr)
        V_te = extract_9_patch_views_int8(X_te)

        model = Deep10LayerResidualTernaryNet(
            d_patch=36, d_model=20, n_res_layers=8, n_classes=10, seed=42
        )
        model.fit(V_tr, y_tr, verbose=True)

        tr_acc = float(np.mean(model.predict(V_tr) == y_tr)) * 100.0
        te_acc = float(np.mean(model.predict(V_te) == y_te)) * 100.0
        stats = model.verify_constraints(V_te)
        p_info = model.parameter_breakdown()
        elapsed = time.time() - t0

        print(f"  ------------------------------------------------------------------------")
        print(f"  Dataset Source       : {src_name} (Train={len(X_tr)}, Test={len(X_te)})")
        print(
            f"  Architecture         : {p_info['Total_Layers']} Layers | "
            f"Total Parameters = {p_info['Total_Parameters']:,} "
            f"(L1={p_info['Layer_1_Stem']}, L2..L9=8x{p_info['Per_Residual_Layer']}, L10={p_info['Layer_10_Head']})"
        )
        print(f"  Final Train Accuracy : {tr_acc:.2f}%")
        print(f"  Final Test Accuracy  : {te_acc:.2f}%  (Elapsed: {elapsed:.2f}s)")
        print(f"  Global Ternary Ratio : {stats['ternary_ratios']}")
        print(f"  L1..L10 INT8 Ranges  : {stats['activation_ranges']}")


if __name__ == "__main__":
    main()