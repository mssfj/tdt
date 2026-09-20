# E42 分類指標による候補選択の短時間比較

各60秒、同じ三値モデル・初期seed0/1/2。CE最小checkpointのvalidation精度。公式test・diagnostic評価0回。

| 方式 | seed0精度 % | seed1 | seed2 | 平均 % |
|---|---:|---:|---:|---:|
| baseline | 86.52 | 86.88 | 87.78 | 87.0600 |
| ce | 87.78 | 87.14 | 87.92 | 87.6133 |
| error | 86.78 | 86.84 | 86.58 | 86.7333 |
| margin | 87.50 | 86.30 | 86.96 | 86.9200 |

baselineは固定k8、ceは候補と独立確認をCEで判定、errorは分類誤り数優先で同数ならCE、marginは最有力誤答と正解の得点差のsoftplusで判定。候補提案は同じ。

これは予備探索であり採択ではない。v5.9最良直接辺拡張のvalidation97.3867%・所要時間16543.3秒/seedを上回る必要がある。ユーザーの短時間探索指示により、この系列の120秒延長は行わない。

詳細：tdt_mnist/results/e42-v60-20260920/summary.json、results.csv、trajectories/。
