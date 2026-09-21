E91 提案用CEの温度（2026-09-21事前登録）
E90 failed_short_screenを受け、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05、nested32、通常FP32選択/独立guard。逆伝播/STE/潜在連続重みなし。
提案の有限差分だけ、logits zに対する損失をT*CE(z/T,y)へ変更。対照rms T=1、候補t05 T=.5/t2 T=2。一次.9/二乗.99のRMS正規化と三値隣接候補は共通。温度はforward推論に含めない。誤分類や確信度の低い例への提案重み付けを変える仮説。候補選択/独立guard/validationは全て元の通常CEを使用し、対照を弱めない。
CPU独立NumPy logsumexpで3温度×3logit尺度、定数シフト不変性を検証。GPU全16層scalar/vector感度相対誤差1%未満、共有pool正逆、初回統計、合法性、通常FP32採否1e-6を監査後reset。
5秒間隔validation CE最小checkpoint（初期含む）。seed0で対照+0.30pp以上かつ低CEの候補のうち最小CEを選ぶ。追加原初期化seed1/2各30秒で対照と比較し双方高精度/低CEを必要とする。未達なら長時間なし。短時間だけで改善方式と採択しない。準備/監査別記、依存ソース凍結、test0。
