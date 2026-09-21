E119 難例重視の提案感度（2026-09-21事前登録）
E118不採択後、原初期化seed0各30秒。rmsはCE、g1/g2は(1-p_correct)^gamma*CE（gamma1/2）の有限差分感度を提案順位に使用。確信度の低い画像を相対的に重く扱う仮説。CEから-expm1(-CE)で1-pを計算。候補採否・validationは通常CE固定。
ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05/RMS統計/nested32、逆伝播/STE/潜在連続重みなし。データ順1195000+seed、3役割batch非重複。追加演算時間込み、準備監査別記、ソース凍結、test0。
CPU独立NumPy loss315ケース（確信度が極端な場合含む）。全16層scalar/vector感度1%未満・共有pool・統計・合法候補・通常FP32評価一致を監査後reset。
validation5秒間隔CE最小checkpoint（初期含む）。対照+0.30pp以上かつ低CEの最小CE候補を選択、独立原初期化seed1/2各30秒で両方高精度低CEが必要。未達長時間なし。成功しても最終精度・STE超え未証明。
