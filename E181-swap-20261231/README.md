# E181 短期反復と共通親の分岐

[事前条件](PROTOCOL.md)・[討議](../E180-steps-20261231/DEBATE_E181.md)・[結果](REPORT.md)

## 保存済み結果を検算する

Python 3.12、NumPy 2.3.5 で assert を有効にし、このフォルダで python report.py を実行する。report.log と照合できる。モデルを使わずに保存されたlogitsから再集計する。監査前は軌跡と分岐の採択のみ検査する。

## 実測を再現する

基点 ae4f6af4bd97d4fe0e4df3c5f567d3f2d2bc9a34 の E168、169、173〜180、tdt_mnist を保存した状態で、別の作業先を使う。CPU版 torch 2.9.1、torchvision 0.24.1。E176で固定したSHAの展開済みMNIST訓練画像・ラベルを tdt_mnist/data/MNIST/raw に置く。

```bash
mkdir ../e181-replay
cp PROTOCOL.md *.py ../e181-replay/
cd ../e181-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test.py
python steps.py bench
# 600秒内の見積もりで成功した場合のみ続行
python steps.py train
python report.py
sha256sum freeze.json
# 軌跡・仮採択とB番号を保存した後のみ監査
python steps.py audit
python report.py
```

budget.json は各コマンドの起動時に残時間を予約、終了時に精算する。setup は0の予約欄。Bなしの事前ベンチはseed5000で方式ごとに3層1巡を暖機し、状態を破棄して次の3層1巡を測定する。本体では初期状態から各方式を独立に開始する。CPU実時間によって完了数は変わる。load はホストの負荷平均で、他処理の影響を完全には識別できない。

## 保存形式

- split.gz はgzip解凍後 np.load。Bは親ごとの監査、Dは親×時期×X/Yの分岐用、poolは全更新列の元番号。history.json の照合は過去保存済みE168、169、173〜180。audit は監査のみ、all は選定・採択も含む。元ID一致、生画像一致、分母の順。train は更新用に使用可能な全候補画像。過去の全履歴を網羅してはいない。
- run00.gz〜run11.gz はseed昇順のgzip JSON。runs 内の順が実行順。steps の offsets は steps.stream(pool,j,n) の選定と採択の開始位置（nは必要な最大位置＋256）。time は完了秒、within は10秒内。seconds は候補生成と前処理、選定、採択・更新の3区間。before/after はネット指紋、edges は全候補、pick は提出、counts と gain は提出順の採択用実測、win は遷移ID（256は無更新）。zeros は更新前の対象層のゼロ辺数、available は8受け手内の残数。fork はSameの試行数をキーとする仮採択。XX等は選定・採択順で、仮変更を毎回戻す。
- logits00.gz〜logits11.gz はgzip解凍後 np.load。y は監査ラベル、各方式の配列は監査logits、方式名_idx が試行数。XX0等は方向と時期別の仮変更後出力。比較元は同じ時期のSame。全監査は通常forwardを256枚ずつ処理。
- attempts.csv は時間外を含む候補残数、密度、採択区分、奇偶別の選択辺実測（無更新は0）。snapshots.csv の t は固定時間、s は試行数。time は最終完了秒、assigned は繰り返し使用する役割を重複計上しない割当数、select_seen と accept_seen は役割別延べ数、unique は実固有数。Swapは奇数試行終了で次の組の2バッチ分を含む。forks.csv は同じ親からの変化。CE減少・マージン増加は正が改善。results.json では件数を合計、CE・マージン・時間を親平均とする。unique は親内固有数の和。wtl は勝・同・敗、without_max は最大の正差1親分を引いた合計。
