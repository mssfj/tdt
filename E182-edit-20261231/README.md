# E182 ゼロ辺の開通と非ゼロ辺の削除

[事前条件](PROTOCOL.md)・[討議](../E181-swap-20261231/DEBATE_E182.md)・[結果](REPORT.md)

## 検算と再現

基点 090f5ce1b2e4d89b6ab0c49c3c0e4e1107870dbd の E168、169、173〜181、tdt_mnist を保持する。Python 3.12、NumPy 2.3.5、CPU版 torch 2.9.1、torchvision 0.24.1。E176でSHA固定した展開済みMNIST訓練画像とラベルを tdt_mnist/data/MNIST/raw に置く。公式val/testは使わない。以下の環境変数で、このフォルダから python report.py を実行すると保存した軌跡の合法性、全状態のダイジェスト、候補再抽出、採択、指標を検算できる。assertを有効にする。logitsは保存値を利用し、応答計算や選抜スコア自体は再計算しない。

別の作業先で最初から実測する手順は以下の通り。

```bash
mkdir ../e182-replay
cp PROTOCOL.md *.py ../e182-replay/
cd ../e182-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test.py
python steps.py bench
# 見積もりが600秒以内の場合のみ続行
python steps.py train
python report.py
sha256sum freeze.json
# 全軌跡、診断選択、B番号、コード、freeze.json を独立のコミットに保存後のみ続行
python steps.py audit
python report.py
```

budget.jsonはbench、train、auditで各起動時に残時間を予約し終了時に精算する。setupは0の予約欄。seed5000で方式ごとに暖機3試行を破棄し、次の3試行を測定。本体は新しい初期状態から独立開始。計時は必須ログのメモリ上の構築まで。終了時刻付与とリスト追加、親ごとの圧縮保存は別処理で総計上に含む。ホスト負荷平均を各軌跡の前後に記録した。実時間断面の試行数は環境で変わる。

## ファイルと指標

- split.gz と logitsNN.gz はgzip解凍後 np.load。前者のBは親別監査IDでpoolが全方式共通の更新用ID。後者は方式別の監査logits、対応する試行数、正解ラベル。history.json は過去保存分の親、標本と照合した記録。allは監査・選定等の和集合、auditは過去監査。overlapは元ID一致数、生画像一致数、分母の順。
- runNN.gz はgzip圧縮JSON。NNはseed−182005。runsのstepsは全試行、diagはEditで追加/削除×正解純増/マージンのみの最初の採択位置（0始まり、該当なしはnull）。edgesは層、受け手、送り手、作用符号。pickとwinは有向候補の位置、256は無更新。reverseはWideの逆符号代理値、actualは対応する採用側候補の代理値。reverse_actionは同じ辺への直前の操作を戻したかを示す。時刻は秒。
- attempts.csv は1始まり。snapshots.csv は親別断面。tは秒、sは試行数。netは初期からの正解数差、harmは初期正解の喪失、reharmは共通断面で一度救済された初期誤答の再悪化を画像ごとに一度数える。CE改善は初期−現在、margin改善は現在−初期。固有数は親ごと。layers.csv は層別操作と密度。events.csv は診断対象の操作直前から直後への変化。results.json は主要集計、判定と監査ファイルSHA。
