# E154：感度と有限三値変更のずれ

36固定状態・144候補、同じR8192で比較。普通のA8、感度用stable A8、下流量子化を外した診断を分離。最後の条件は別関数の診断で、元モデルの真の微分ではない。

- early: {"stage": "early", "candidates": 48, "raw_predicts_improve": 35, "raw_improve_ordinary_worse": 8, "raw_improve_stable_direction01_worse": 13, "stable_direction01_improve_finite_worse": 5, "stable_finite_improve_ordinary_worse": 1, "quantized_vs_no_quant_finite_sign_disagree": 1}
- middle: {"stage": "middle", "candidates": 48, "raw_predicts_improve": 42, "raw_improve_ordinary_worse": 6, "raw_improve_stable_direction01_worse": 7, "stable_direction01_improve_finite_worse": 5, "stable_finite_improve_ordinary_worse": 0, "quantized_vs_no_quant_finite_sign_disagree": 3}
- late: {"stage": "late", "candidates": 48, "raw_predicts_improve": 39, "raw_improve_ordinary_worse": 15, "raw_improve_stable_direction01_worse": 11, "stable_direction01_improve_finite_worse": 11, "stable_finite_improve_ordinary_worse": 0, "quantized_vs_no_quant_finite_sign_disagree": 7}

raw/EMA/RMSの同一4候補内の実測CE・精度に対する順位損失はsummary.jsonに保存。各ずれは相互作用するため、件数を足して原因の寄与率としない。局所方向差分の半径依存を保存。原初期化での学習改善を測る実験ではない。
