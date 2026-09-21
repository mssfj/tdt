E115 後半の誤分類率併用採否（2026-09-21事前登録）
E114で候補順位変更はCE改善だが精度悪化。次は採否の学習目的を変更。E71 seed0 best.pt共通親（97.64%、CE.07637000694）、各30秒、感度B8192/radius.01/reset、通常RMS感度提案/nested32共通。
選択および独立guardのscoreをCE+lambda*誤分類率とする。rms lambda0対p01 .1/p05 .5。同じ通常FP32 forward logitsからargmax（同点は最初のclass）による誤分類率を計算、追加forwardなし。提案感度は従来CEの有限差分。3役割batch非重複、データ順1155000+seed。全計算費用を時計に含む。評価器lossesはこの複合scoreであり候補方式の採用がCE単独改善を保証すると述べない。
ReLU/9×10/99954三値/16層/A8/固定scale共通、逆伝播/STE/潜在連続重みなし。validationは通常CE/精度を計算し5秒間隔CE最小checkpointを選ぶ（親含む）。報告モデル選択規則を変更しない、test0。
CPU独立NumPy logsumexp/argmax参照312ケース。全16層既存感度監査は通常CE評価器で行い、追加で実複合評価器の選択7候補/guard2候補を独立full forward+NumPy scoreと1e-6未満で照合後reset。準備監査別記、ソース凍結。
初回候補は対照より高精度低CEかつ親+0.04pp以上低CEが必要、合格候補の最小CEを選択。同一親の追加データ順1/2で各30秒、両方対照より高精度低CEかつ親精度以上を要求。独立モデルseedではなく成功しても最終精度/STE超え未証明。未達長時間なし。
