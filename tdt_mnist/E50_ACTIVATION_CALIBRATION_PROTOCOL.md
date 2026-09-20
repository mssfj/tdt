# E50 学習済み状態の活性化校正（事前登録）
E48 seed0の最小CEcheckpoint（validation97.20%）に対し重みを変更せず、活性化のみを比較する短い診断。E49では全training候補選択が精度改善条件未達だったため長時間延長しない。
候補：ReLU、Leaky ReLU0.1、Leaky ReLU0.5、SiLU、温度付きSiLU x*sigmoid(beta*x) beta=0.8,1.25,1.5,2.0。共通betaを全7箇所へ適用する。beta=1は既存SiLUと完全一致させる。三値重み・層スケール・A8・入力は不変。
8候補すべてのtraining50000例CEとvalidation5000例CE/accuracyを記録する。選択はtraining CE最小のみ。validationを見て他候補へ選択を差し替えない。test使用0。
全training最小CEの候補が元のSiLUよりvalidation CEが低く、accuracyも上がる場合だけ有望な校正として保持する。単独seedでの採択はしない。
betaは1個の共通離散ハイパーパラメータであり、三値重み数に含めず明示する。浮動小数点の潜在重みや逆伝播は導入しない。前半学習でこのbetaを使ったと主張しない。
実行前にGraph/eagerと通常forward、端数mask、元のSiLU forward完全一致を監査。準備・全件評価の時間を記録し、候補方式全体の時間にはE48の全祖先を加える。
