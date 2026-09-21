E117 確率二乗誤差を使う提案感度（2026-09-21事前登録）
E116不採択後、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05/RMS統計/nested32。rmsは提案CE、brierはsum_k(softmax(logits)_k-onehot(y)_k)^2、mixはCE+.5*brierの有限差分感度で候補を順位付け。選択/独立guard/validationは従来の通常CEで固定。E115/116の誤分類率併用採否とは変更箇所が異なる。逆伝播/STE/潜在連続重みなし。
CPU独立NumPy softmax/logsumexp/二乗誤差312ケース。全16層でscalar/vector有限差分1%未満、共有pool、統計、合法候補、通常FP32評価器一致を監査後reset。提案surrogateのrounding-stable suffixは従来共通。ソース凍結、監査準備別記、追加計算時間に含む。データ順1175000+seed、3役割batch非重複、test0。
validation5秒間隔CE最小checkpoint（初期含む）。対照+0.30pp以上かつ低CEの候補から最小CEを選択、独立原初期化seed1/2各30秒で両方高精度低CEが必要。未達長時間なし。成功しても最終精度・STE超え未証明。
