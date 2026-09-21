E93 感度選抜＋直接辺再評価（2026-09-21事前登録）
E92 failed_short_screen後、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05、nested32、通常FP32選択/独立guard、逆伝播/STE/潜在連続重みなし。
対照rmsは従来RMS感度順位。g32/g64は同じRMS感度で合法隣接変更の予測損失差が小さい上位32/64重みを選抜し、選抜辺の両隣接方向をDirectEngineで個別評価、損失差順にnested候補を作る。直接評価は安定コード積suffixによる近似で、通常FP32モデルと完全同一とは主張しない。個別差<-1e-5のみ提案。最終選択/独立guardは通常FP32 CE。感度と直接評価は同じproposal batch、選択/guardとは非重複。追加評価の全費用を時間/workへ計上。感度と直接のGraphは別pool。
CPU独立合法順位の乱数/零/tie×32/64を検証。GPU全16層感度scalar/vector相対1%未満、全16層直接差の4辺×両方向scalar/vector絶対1e-6、共有pool正逆、guided indicesの独立NumPy順位一致、guided eager/graph一致、三値合法性、FP32採否を監査して統計reset。
5秒間隔validation CE最小checkpoint（初期含む）。seed0で対照+0.30pp以上かつ低CEの候補の最小CEを選択し追加初期化seed1/2各30秒で対照比較、両方高精度/低CEが必要。未達なら長時間なし。準備/監査別記、依存ソース凍結、test0。
