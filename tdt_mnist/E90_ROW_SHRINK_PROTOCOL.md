E90 出力ユニット内の感度二乗統計共有（2026-09-21事前登録）
E89 failed_short_screenの後、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05、nested32、通常FP32選択/独立guard、逆伝播/STE/潜在連続重みなし。
感度一次beta.9/二乗beta.99の平均とバイアス補正は固定。各重みの二乗統計vと同じ出力ユニット行の平均vrowを混合し、score=mhat/(sqrt((1-alpha)*vhat+alpha*mean_row(vhat))+1e-8)。alpha=0対照rms、.5候補mix05、1候補row。個々の推定ノイズを行平均で抑える代わりに、入力辺ごとの大きさ補正を失う影響を比較。統計は提案専用でforward重みではない。
CPU独立NumPyの全3行列形状×3alpha×零/乱数/疎な統計でscoreと合法候補順位を検証。GPU全16層scalar/vector感度相対1%未満、共有pool、一次二乗統計、合法候補、通常FP32採否1e-6を監査。監査後reset。
5秒間隔のvalidation CE最小checkpointを選択（初期含む）。seed0対照+0.30pp以上かつ低CEの候補から最小CEを選び、追加原初期化seed1/2各30秒で対照と比較、双方高精度/低CEが必要。未達は長時間なし。短時間のみで改善学習則と採択しない。準備/監査別記、依存ソース凍結、test0。
