# E183 採択規則の短期比較

[事前計画](PROTOCOL.md)・[議事録](../E182-edit-20261231/DEBATE_E183.md)・[結果](REPORT.md)

## 実行手順

基点 7d7bf8ca163fab081ee65aefe0d5390d2178d58b の E168、169、173〜182、tdt_mnist を保持する。Python 3.12、NumPy 2.3.5、CPU版 torch 2.9.1、torchvision 0.24.1。E176でSHA固定した展開済みMNIST訓練画像とラベルを tdt_mnist/data/MNIST/raw に置く。公式val/testは使わない。assertを有効にする。別の作業先で最初から実測する手順は以下の通り。

```bash
mkdir ../e183-replay
cp PROTOCOL.md *.py ../e183-replay/
cd ../e183-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -e
python entry.py setup
python entry.py bench
python entry.py train
python entry.py test
python entry.py verify
sha256sum freeze.json
# 全軌跡、診断選択、B番号、コード、freeze.json を独立のコミットに保存してから次へ
python entry.py audit
python entry.py report
```

各実行の起動時にbudget.jsonへ残時間を予約し終了時に精算する。実測時の初回setupはinitial_entry.txtで同名モジュールを読み込んだため、E183専用テストの完了を証明しない。計測開始後に起動処理を修正し、別プロセスでtest.pyのファイルを明示して監査前に検査した。修正版はsetupでも専用テストを実行する。規則・本体・データは変更なし。実時間の負荷で完了数は変わる。seed5000の3試行を暖機後、状態を破棄して3試行を測定。計時はログのメモリ上の構築まで。終了時刻付与とリスト追加、圧縮保存は総計上に含む。

## 保存値の検算

このフォルダから上記の環境変数で次を実行する。候補抽出、採択規則、状態、保存logitsからの指標を再計算する。16辺forwardや応答値は保存値を使う。

```bash
python -c "import report; report.verify(); report.main()"
```

- split.gz と logitsNN.gz はgzip解凍後 np.load。前者のBは親別監査ID、poolは更新用ID。後者は方式別logits、試行数、正解ラベル、初回分岐直前と3仮採択直後。history.json のoverlapは元ID一致数、生画像一致数、分母。allは過去選定・監査等の和集合、auditは過去監査。
- runNN.gz はgzip圧縮JSON、NNはseed−183005。runsのstepsは全試行。edgesは層、受け手、送り手、作用符号。pick、win、virtualは0始まりの候補ID、256は無更新。virtualはBase、Strict、SafeMargin順。counts、loss、rescue、gainはpick順の16値。diagは共通採択数と各到達位置、firstは初回分岐の0始まり位置、照合ハッシュ、各決定。
- attempts.csv は1始まり。snapshots.csv は親別断面。tは秒、sは試行、matchは同じ採択数に初めて達した時点。netは初期からの正解数差、harmは初期正解の終端喪失、reharmは共有断面で一度救済された初期誤答が再悪化した画像の数。CE改善は初期−現在、margin改善は現在−初期。固有数は親ごと。events.csv は最初の共通状態での無更新に対する各決定のB差。results.jsonは主要集計、ゲートと監査ファイルSHA。
