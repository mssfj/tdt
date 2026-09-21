E88R2 有限差分二次応答による三値変更候補（2026-09-21事前登録）
E87不採択後、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05、隣接nested32、通常FP32選択/独立guard、逆伝播/STE/潜在重みなし。
対照rmsは標準感度一次.9/二次.99正規化。候補h01/h1は層出力の対称有限差分から一次応答sと二次応答q=(Lplus+Lminus-2Lcenter)/eps^2を計算し、G=mean(s*x)*scale、H=max(mean(q*x^2)*scale^2,0)とする。G/Hをともにbeta.9で移動平均・バイアス補正し、各合法変更delta=+-1の予測差Ghat*delta+0.5*lambda*Hhat*delta^2が負の順に最大32を選ぶ。lambda=.1/1を比較。Hは量子化モデルの真のHessianではなく、有限幅・対角・非負近似で、交差項を無視する。予測は通常FP32実測採否で検証する。Hはforward重みにならない。
基準損失用の追加suffix計算費用を時間とworkへ含める。CPU既知二次関数の一次/二次応答（交差項あり・非凸含む）と独立NumPy候補順位を検証済み。GPU全16層scalar/vector一次/二次応答相対誤差1%未満、共有poolの両応答、初回統計、合法性、FP32採否を監査。未達なら該当条件学習を始めない。監査後reset。
5秒間隔CE最小checkpoint（初期含む）。候補が対照+0.30pp以上かつ低CEなら最小CEを追加初期化seed1/2各30秒で対照と比較し、両方高精度/低CEを必要とする。未達なら長時間なし。準備/監査別記、test0。

E88はeager監査時に二次応答tensorの参照を置換し、Graph再実行の書込先と乖離する実装不備のため無効化・SIGTERM停止した。全結果を除外し別rootで再実行する。R2は二次応答bufferを構築前に確保しcopy_で更新、eager/graph/別batchでdata_ptr不変と値一致を追加監査する。比較条件・閾値は変更しない。旧ソース/ログ/結果を保持する。
