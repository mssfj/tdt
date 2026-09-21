E118 提案感度のみラベル平滑化（2026-09-21事前登録）
E117未達後、原初期化seed0各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128/radius.05/RMS統計/nested32共通。rmsは通常CE感度、s05/s10はtarget=(1-alpha)*onehot(y)+alpha/10のCE感度、alpha .05/.1。候補生成時のクラス確信度を抑える仮説。入力や推論モデル変更なし、原ラベルは共通で学習目的だけ変更。逆伝播/STE/潜在連続重みなし。
選択/独立guard/validationは通常CE、validation5秒間隔CE最小checkpoint（初期含む）。データ順1185000+seed、3役割batch非重複。追加演算は時計内、準備監査別記、ソース凍結、test0。
CPU独立NumPy平滑targetとlogsumexp参照312ケース。全16層scalar/vector有限差分1%未満・共有pool・統計・合法候補・通常FP32評価一致監査後reset。
対照+0.30pp以上かつ低CEの最小CE候補を選び独立原初期化seed1/2各30秒、両方高精度低CEが必要。未達長時間なし。成功しても最終精度やSTE超え未証明。
