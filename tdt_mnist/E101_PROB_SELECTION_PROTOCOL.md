E101 後期の確率的候補選択（2026-09-21事前登録）
E100不採択後、共通E71 seed0 best（97.64%/CE.07637000694274902、親学習3765.13秒）から統計reset各30秒。ReLU/9×10/99954三値/16層/A8/固定scale/B8192/radius.01/nested32、逆伝播/STE/潜在連続重みなし、test0。同一親データ順比較。
RMS感度候補生成は固定。対照rmsはselection CE最小/guard厳密改善のみ。prob_selectは7個のnested候補（stay含む）をexp(-(CE-minCE)/T)に比例した確率で選択、T=.0001、guardは厳密改善のみ。prob_bothは同じ選択にguard温度.0001（delta>=0もexp(-delta/T)で採用）を組合せる。同じ重みの候補が重複しても7indexをそのまま抽選対象とし、重複を除去しない。全条件毎step同じ2個の採否系乱数を消費し、data/proposal RNGと分離。stay選択数・非改善selection候補数・非改善guard採用数を保存。E98はselection最小のままであり、その制限を変更する新仮説。
CPU高精度Decimalの確率累積参照・温度0 argmin一致・定数シフト不変性48ケースと既存guard3108ケースを必須とする。実親/B8192の全16層感度/共有pool/統計/合法性/通常FP32損失監査後reset。準備/監査別記、ソース凍結。
validationモデル選択は通常CEのまま。5秒間隔CE最小checkpoint（親含む）。対照より高精度/低CEかつ親+0.04pp以上/低CEの候補から最小CEを選択。同一親追加データ順1/2で対照と各30秒、双方高精度/低CEかつ親精度以上を要求。未達は長時間なし、合格だけで最終精度・独立モデルseed再現とはしない。
