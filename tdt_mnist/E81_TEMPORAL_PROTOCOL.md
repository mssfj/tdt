E81 感度の時間平均速度（2026-09-21事前登録）
E80不採択後、原初期化seed0各30秒。対照rmsの一次beta0.9に対し候補beta05は0.5、beta099は0.99。二次beta0.99は共通、両方バイアス補正、score=mhat/(sqrt(vhat)+1e-8)。重みが離散的に変わる学習で、過去の感度を保持する長さの影響を切り分ける。全条件同じTemporalMomentEngine。
同じReLU/9×10/99954三値/16層/A8/固定scale、B128/radius0.05、隣接nested32、通常FP32選択/独立guard、逆伝播/STE/潜在重みなし。
CPU独立NumPy時系列参照で全betaの統計と補正scoreを確認。GPU全16層有限差分1%未満/共有pool/初回統計/合法性/FP32採否を監査してreset。準備/監査費用別記、学習時計は提案/採否/validation/保存込み。
5秒間隔のCE最小checkpoint（初期含む）。対照+0.30pp以上かつ低CEの候補から最小CEを選択し、追加初期化seed1/2で対照と各30秒比較。両方高精度/低CEが必要。未達なら長時間なし。test0。
