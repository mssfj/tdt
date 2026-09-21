E107 RMS感度順位への入力変位補正（2026-09-21事前登録）
E106不採択後、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05/nested32/通常FP32選択・独立guard、逆伝播/STE/潜在連続重みなし、test0。
対照rmsは従来RMS感度。候補は通常forward traceの量子化入力Xの列別q=mean(X^2)、metric=q/max(mean(q),1e-12)+.1を使い、RMS正規化後のscoreをmetric^powerで割る。p05 power.5/p1 power1。更新による出力変位の大きさに対して候補順位を調整する仮説。追加forward費用を時間/workへ計上。学習統計m/v自体は従来と同じ。E72の全入力二次モーメント逆行列によるRMS前の感度補正とは異なり、対角成分をRMS後の順位へ適用する。入力前処理や推論モデルは変えない。
CPU独立NumPyの2power×乱数/零/不均一尺度/重複列8ケース。GPU全16層scalar/vector感度相対1%未満、共有pool正逆、初回統計、合法候補、FP32採否1e-6に加え入力metricと補正scoreをNumPyとrtol1e-5/atol1e-7で比較し監査後reset。準備/監査別記、ソース凍結。
5秒間隔validation CE最小checkpoint（初期含む）。対照+0.30pp以上かつ低CEの候補から最小CEを選び、独立原初期化seed1/2で対照と各30秒、双方高精度/低CEが必要。未達は長時間なし。短時間だけで最終精度や学習則採択としない。
