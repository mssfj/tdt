# E56 全件の誤分類率を含む目的関数

候補作成から集合選択まで、training50000例のCE+lambda*誤分類率を用いた。lambda=1/10を各30秒、共通親はE48 best。validationのcheckpoint選択は通常CEのまま。全層のGraph/eager・単独変更の通常forward一致、代表層の全件辺差と別評価器一致を監査。

| lambda条件 | 主精度 | 主CE | 終端精度 | 終端CE |
|---|---:|---:|---:|---:|
| fulltrain-error1-zero | 97.20% | 0.100864 | 97.18% | 0.101390 |
| fulltrain-error10-zero | 97.20% | 0.100864 | 97.20% | 0.102819 |

どちらも親がCE最小で、主精度改善なし。途中のaccuracyだけでcheckpointを差し替えない。長時間延長しない。testなし。
