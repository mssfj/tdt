E116 原初期化からの誤分類率併用採否（2026-09-21事前登録）
E115後半比較未達後の段階差検証。E115判定は変更しない。原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、感度B128/radius.05/reset、標準RMS感度提案/nested32、選択128/独立guard128。
score=CE+lambda*誤分類率、rms0/p01 .1/p05 .5。実装はE115と同じClassificationScoreEvaluator。候補生成はCE有限差分、候補の選択/独立guardは複合score、validationは通常CE・精度で5秒間隔CE最小checkpoint（初期含む）。逆伝播/STE/潜在連続重みなし。データ順1165000+seed、step内3役割非重複。追加演算時計内、準備監査別記、ソース凍結。
既存CPU独立NumPy score312ケース合格を要求。E115全16層感度/実複合score候補full forward+NumPy参照1e-6未満監査を原初期化B128で実行後reset。test0。
対照+0.30pp以上かつ低CEの候補から最小CEを選び、独立原初期化seed1/2で対照と各30秒比較。両方高精度低CEが必要。未達は長時間なし。初期短時間改善は最終精度改善やSTE超えの証明ではない。
