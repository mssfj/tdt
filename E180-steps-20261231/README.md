# E180 初期の短期直列更新

[討議](../E179-crossfit-20261230/DEBATE_E180.md)・[事前条件](PROTOCOL.md)・[結果](REPORT.md)

## 保存結果の検算
Python 3.12、NumPy 2.3.5。assert を有効にして、このディレクトリで python report.py を実行する。監査ログをモデルなしで再集計し report.log と比較できる。採点前に同じコマンドを実行すると凍結と軌跡の検査だけを行う。

## CPU実測の入口
基点 3741acccb7d56b33cd63ec1780857fc1adb3e3d0 の E168、169、173〜179、tdt_mnist を残す。CPU版 torch 2.9.1、torchvision 0.24.1。E176のSHAに対応した展開済みMNIST訓練画像・ラベルを tdt_mnist/data/MNIST/raw に配置する。新しい作業先でのみ再実行する。

```bash
mkdir ../e180-replay
cp PROTOCOL.md *.py ../e180-replay/
cd ../e180-replay
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python test.py
python steps.py bench
# benchが成功し、見積もりが600秒以内の場合のみ続行
python steps.py train
python report.py
sha256sum freeze.json
# 全軌跡とB番号を保存した後で実施
python steps.py audit
python report.py
```

budget.json は起動時に残額を予約し、終了時に実時間に精算する。試験時、最初の事前チェックはraw参照のimport漏れで標本抽出前に停止した。setup.log がその記録。修正後も5.290秒を setup に計上した。新規実行ではsetup=0。ウォームアップはseed5000の別モデルを破棄し、本計測は毎回初期親を再生成する。時間あたりの試行数は負荷等で変動する。過去の軌跡のハッシュを新規の時間測定と同一にする必要はない。

## 保存形式
- history.json は新旧親の識別情報と過去標本照合。all は過去選抜・採択を含み、audit は監査だけ。元ID、生画像、分母の順。train は更新用に利用可能な全画像。split.gz は gzip 解凍後 np.load で読む。pool はBを除いた生画像一意の元番号、Bは親ごとの監査番号。過去実験の全履歴を網羅するものではない。
- parent00.gz〜parent11.gz は gzip JSON。親はseed昇順、キーは実行順。load と load_end はホスト負荷の1・5・15分値で、他プロセスの影響は切り分けられない。各試行の標本は steps.stream(pool,j,offset+width) の offset から width 枚。Fixed は常に先頭。Pool/Fixed/UniformPool は512枚を2分割、Cross は先頭256枚で選抜、後半256枚で採択。seen は延べ入力枚数で、16辺の内部再評価は重複計上しない。
- before/after はネット重みの指紋、prior/state はFairS履歴の指紋。候補 edges は層・受け手・送り手・符号、pick は16遷移ID、counts と gain はその順に採択標本での純増と平均マージン改善。win=256 は無更新。time は開始からの秒数、within は4秒以内の完了。追加試行を含め全記録を保存した。
- b00.gz〜b11.gz は gzip 解凍後 np.load。y は監査ラベル、方式名は監査logits、方式名_idx は状態の試行番号。0、2、4秒と全方式が完了した共通試行数までの各断面、SameとUniformの12試行を対象とした。共通試行には最低数確保のための時間外試行も含む。
- units.csv は各親・方式・断面別。t は秒、s は試行数。time は断面内の最終完了時刻。relapse は初期不正解から途中で正解し当該断面で再度不正解になった数で、監査した断面に限る。results.json は全12親分の揃う断面を集計。time・CE・マージンは親平均、その他の件数は合計。unique は親内固有枚数の合計で親間の重複を含む。no_update は未更新試行数÷試行数。親別差はseed昇順、wtl は勝・同・敗。
