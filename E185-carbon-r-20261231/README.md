# E185 Carbon-R 候補選定3方式

[事前固定](PROTOCOL.md)・[議事録](../E184-top8-20261231/DEBATE_E185.md)・[結果](REPORT.md)

## 再現

基点 d7f0d680ff0dc7f3be0cb28fbbab22885558a867 の E168、169、173〜184、tdt_mnist を保持する。Python 3.12、NumPy 2.3.5、CPU版 torch 2.9.1、torchvision 0.24.1。E176でSHA固定した展開済みMNIST訓練画像とラベルを tdt_mnist/data/MNIST/raw に置く。公式val/test、BP、STE、GPUは使わない。assertを有効にして別の作業先で実行する。

```bash
mkdir ../e185-replay
cp PROTOCOL.md *.py ../e185-replay/
cd ../e185-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -eo pipefail
python entry.py setup 2>&1 | tee setup.log
python entry.py bench 2>&1 | tee bench.log
# B.json・split.gz と実装、事前テスト証拠をコミット
python entry.py train 2>&1 | tee train.log
python entry.py verify 2>&1 | tee verify.log
sha256sum freeze.json
# 全軌跡、B番号、診断対象、コード、検査ログをコミットした後だけ進む
python entry.py audit 2>&1 | tee audit.log
python entry.py report 2>&1 | tee report.log
```

setupはtest.pyを絶対パス指定する。初回はUの抽出順での符号列とIDソート後の符号列を直接比較した検査が失敗した。修正版で辺IDと符号の対応を独立に再生成して照合した。選定コードは変更していない。初回の記録はfailed*とfailure-times.txtに保存した。予約書込みから失敗ログまで7.37秒。最初のファイル修正は読取専用で書き込めず、予約済みのため起動直後に終了した。これらを含め15秒を保守的に壁時計・CPUの両方に加算した。クリーンな再現ではfailed.logはコピーしない。再生検算の初回はJSONリストとメモリ上のタプルを直接比較したため、型の差で停止した。verify-original.txt が当初のreport.py。before-fix.json の全ハッシュを照合し、比較値を同じJSON型に正規化する一箇所だけを修正した。recovery.pyはその時の記録であり、新規再現では実行しない。verify-times.txtの失敗所要6.47秒を含め12秒を両台帳のtrain欄に加算した。再現用report.pyには既に反映済み。初回固定・訓練・採択・監査対象は不変。各プロセス起動時に残時間を予約し終了時に精算する。budget.json は各工程の経過秒、cpu.json はプロセスCPU秒。転送・GitHub待ちと文書作成は計上外。時刻断面の試行数はホスト負荷で変動する。暖機はseed5000の別状態で行い、状態を破棄する。

保存値の検算には同じ環境で次を実行する。全試行で候補再抽出、記録した順位からの選抜、Uの独立乱数、採択、状態再生を検査する。各軌跡の第一試行はforwardも再計算する。以降の得点およびB logitsは保存値を使用する。

```bash
python -c "import report; report.verify(); report.main()"
```

## 生データ

- split.gz と logitsNN.gz はgzip解凍後 np.load。Bは親別監査ID、poolは更新ID。logitsは方式別の監査値と試行数、正解ラベル。history.json のoverlapは元ID一致数、生画像一致数、分母。allは保存された過去選定・監査等の和集合、auditは過去監査。個別実験で保存されなかった利用履歴は追跡不能。
- runNN.gz はgzip圧縮JSON。NNはseed−185005。runsのstepsは締切をまたぐ試行も含む。edgesは層、受け手、送り手、作用符号。pickとwinは0始まりの有向候補ID、256は無更新。counts、loss、rescue、gainはpick順の純増、喪失、救済、平均margin改善。T/Qは代表符号の全順位rankと選抜得点scoreを保存。Uは代理得点なし。secondsは前処理・候補生成、選抜と基底logits、通常8辺実測、決定・更新の順。時間判定は必須メモリ記録後のtime。圧縮・保存は各16秒の外で総予算に含む。
- attempts.csv は試行1始まり。refillまたはdeficitはdrawの局所不足、fillは受け手不足への選抜時補填、shortはプール不成立。snapshots.csv は親別断面。tは秒、sは試行、aは受理。netは初期からの正解純増、harmは初期正解の喪失、reharmは監査断面で一度救済された初期誤答の再悪化画像数。CE改善は初期−現在、margin改善は現在−初期。distinctとmaxshareは各試行の受け手数と最多受け手比率の和。固有数は親ごと。checks.json は未到達と不足、results.json は主要集計、判定、監査ファイルSHA。未到達のある方式の当該合計は生成しない。
