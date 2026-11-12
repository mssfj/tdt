# E166：TDT：出力誤差駆動・全層探索・逐次補償によるMNIST学習

## 目的

**逆伝播・STEを使わずに**、10クラスの出力誤差から重みの離散状態遷移を決定する学習アルゴリズムの検証実装です。学習時にバッチCEによる候補順位付けは行いません。

### ネットワーク仕様

| 項目 | 設定 |
|---|---|
| 入力 | MNIST 28×28 = 784（ピクセルを0～127のsigned INT8に量子化） |
| 第1隠れ層 | 12ニューロン、ReLU、INT8活性値（0～127） |
| 第2隠れ層 | 24ニューロン、ReLU、INT8活性値（0～127） |
| 出力層 | 10ニューロン、実数logit（整数内積を固定値で割る） |
| 重み | すべて **{-1, 0, +1}**、INT8保存 |
| 重み数 | **784×12 + 12×24 + 24×10 = 9,936** |
| バイアス | なし |
| 整数量子化 | 第1層は16で除算、第2層は3で除算、四捨五入後ReLUと127で飽和。logitは24で除算。定数はCLI引数で変更可能 |
| 学習法 | 出力誤差による全層探索、逐次補償、候補の厳密な差分Forward |
| 依存パッケージ | NumPyのみ（MNISTデータは標準ライブラリurllibで取得） |

量子化は学習中も一貫して使用し、評価時だけ量子化する方式ではありません。

## 更新則（デフォルト）

1. 1サンプルを**一度だけ通常Forward**し、第1・第2隠れ層の整数preactivationとINT8活性値、10クラスのlogitを保存します。
2. 出力層直前→第2隠れ層→第1隠れ層（入力側）のすべての層で、`-1↔0↔+1` の1段階遷移を列挙します。候補の評価量は **正解クラスのlogitの変化 Δz_y**（最大化）です。各層の最良候補を比較して、全層の最良候補を仮適用します。
3. 重み遷移の影響を**差分Forward**で厳密に求めます。出力層の変更なら単一logit、第2隠れ層なら対象ニューロンの活性値、第1隠れ層なら対象ニューロンから出力までの全ての下流活性値を更新します。
4. **仮適用後にはじめてCEを算出します**。CEが改善すれば採用します。悪化または改善不足なら、元の確率とlogit変化から最もCE悪化に寄与した誤答クラス`k`を見つけ、同じ全層探索で **Δ(z_y − z_k)** を最大化する遷移を追加します（既に変更した辺は同一トランザクション内で再使用しません）。
5. 補償を追加した後でCEが改善すれば、一連の重み変更をまとめて採用します。改善しなければ**全変更を逆順でロールバック**し、別の正解クラス候補を試します。
6. 1サンプルでこの処理を反復し、更新ができなくなるか、CE閾値・探索回数制限に達した時点で次のサンプルに進みます。

**重要**：CEは「候補選定」には使わず、仮適用した後の**採用・棄却**にだけ使います。また、トランザクション内の各遷移は中間状態でCEが悪化していても許しますが、最終的に改善しなければ採用しません。

### 損失の厳密な悪化寄与

正解クラスを`y`、更新前のSoftmax確率を`p_k`、更新によるlogit変化を`Δz_k`とすると、

`ΔCE = log[Σ_k p_k exp((Δz_k − Δz_y)/logit_div)]`

です。`k≠y`の相対的な悪化寄与は

`c_k = p_k × [exp((Δz_k − Δz_y)/logit_div) − 1]`

で判定します。この寄与は**補償対象の誤答クラスを選ぶためだけ**に用い、各辺の候補順位付けにCEを使うものではありません。

## 実行方法

リポジトリのルートから `cd tdt_mnist/e166` して実行してください。生成データとログは本ディレクトリ内の `.gitignore` 対象です。

[実験索引・前提・検証状況](../../doc/tdt-v7/E166/README.md) を参照してください。


Python 3.10以上、`numpy`が必要です。

```bash
python -m pip install numpy
```

**まずデータなしの正確性テスト**：

```bash
python tdt_mnist_error_compensation.py --self-test
```

小規模検証（MNISTデータのダウンロードと学習を行います）：

```bash
python tdt_mnist_error_compensation.py \
  --train-limit 2000 --test-limit 1000 --epochs 2 \
  --max-updates 4 --max-retries 3 --max-compensations 3
```

MNIST全件の検証：

```bash
python tdt_mnist_error_compensation.py \
  --train-limit 0 --test-limit 0 --epochs 5 \
  --max-updates 4 --max-retries 3 --max-compensations 3 \
  --output-dir run_full
```

異なる探索基準の**対照実験**（正解クラスと最大競合クラスのマージン。原案と別の更新則です）：

```bash
python tdt_mnist_error_compensation.py \
  --primary-objective margin --output-dir run_margin
```

補償で誤答クラスのlogitだけを下げる対照実験：

```bash
python tdt_mnist_error_compensation.py \
  --compensation-mode wrong-logit --output-dir run_wrong_logit
```

再計算による差分Forwardの検証（非常に多くの追加Full Forwardが発生します）：

```bash
python tdt_mnist_error_compensation.py --train-limit 100 \
  --epochs 1 --debug-check --output-dir run_debug
```

## 出力

`tdt_runs/`（または`--output-dir`で指定した場所）へ次を保存します。

- `history.csv`：epoch別のtrain/test CE・Accuracy、更新採択数、各層採択数、候補トライ数、rollback、補償数、正解クラス候補のCE悪化数、回復数、**出力重みの+1比率**、出力重みの行間分散、計算時間
- `ternary_epoch_XX.npz`：全3層の三値INT8重み、量子化係数、epoch・seed

**精度に関する重要な注意**：この実装はアルゴリズムを検証する研究用コードであり、MNISTの高精度学習を保証しません。関連する別の数字データ（MNISTとは異なる、8×8の手書き数字を28×28に拡大したもの）での予備試験では、デフォルトの「正解クラスlogitを最大化」方式が**出力層の重みを+1に飽和させ、10クラスのlogitが同値に近づく**現象を確認しました。これは、サンプルごとのCEが下がっても汎化性能が上がるとは限らないという、検証対象の**失敗モード**です。`w3_plus_fraction`と`w3_row_variance`を必ず観察してください。

CPUで実行するNumPy実装です。GPUを使わず、約1万パラメータに対する遷移候補と差分伝播の正確性を優先しています。

## 制限と解釈

- `max-updates`と`max-retries`を設けているため、これらの上限に到達した場合、CEの厳密な局所最小値・大域最小値を保証しません。
- 非ゼロの活性化・legal遷移が存在しない場合などには、探索が止まります。
- 出力層のlogitには絶対的な「正解値」がないため、基本版では「正解クラスのlogit誤差の低減」を**正解logitの増加**と定義しています。この選択そのものが上記の飽和を引き起こし得ます。
- 1サンプル上での改善を認めるだけで、他サンプルへの損失増加を抑制しません。train/testは監査指標として評価しますが、更新の採否には使いません。