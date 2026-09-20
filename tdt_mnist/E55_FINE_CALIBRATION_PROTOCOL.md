# E55 SiLU近傍の微細な校正（事前登録）
E50ではtraining CE最小がbeta=1のSiLUだった。beta0.8は0.083441、1は0.076913、1.25は0.079876であり、training損失が低かった1近傍を細かく確認する。validationの最高精度を選ぶための探索ではなく、選択はtraining50000例のCE最小に固定。
E48 bestの重みを固定し、x*sigmoid(beta*x)でbeta=0.9,0.95,1,1.025,1.05,1.075,1.1を比較する。1は既存SiLUをそのまま実装。共通beta1個を全7箇所に適用する。逆伝播・潜在連続重み・test利用なし。
全候補のtraining CEとvalidation CE/accuracyを保存。training CE最小の候補が元のSiLUよりvalidation CEも精度も改善した場合だけ候補として保持。単一seedでは採択しない。監査・費用計上はE50と同じ。後続の最終方式を作る場合は、このグリッドを凍結して別seedを確認する。
