E92 採用された重み変更後の感度記憶減衰（2026-09-21事前登録）
E91 failed_short_screen後、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05、nested32、通常FP32選択/独立guard、逆伝播/STE/潜在連続重みなし。
通常RMS感度提案に対し、guard採用時のみ、実際に変更された重みの一次統計mへretentionを乗じる。対照rms1、候補half.5/clear0。重み書込前に変更maskを計算。二乗統計とstep数は維持、全体時刻の従来補正係数も維持。変更後の統計は意図的に弱めた記憶であり、不偏推定と主張しない。未変更重み/不採用候補の統計を減衰しない。古い局所方向が連続更新を妨げる仮説を検証。潜在重みではない。
CPU独立NumPy100step×3retentionで採用/不採用の混合列を確認。GPU全16層scalar/vector感度相対1%未満、共有pool、初回統計、合法性、通常FP32採否1e-6、changed maskによる減衰と二乗統計/stepの不変を監査後reset。
5秒間隔validation CE最小checkpoint（初期含む）。seed0で対照+0.30pp以上かつ低CEを満たす候補の最小CEを選択し、追加初期化seed1/2各30秒で対照と比較、双方高精度/低CEが必要。未達なら長時間なし。準備/監査別記、依存ソース凍結、test0。
