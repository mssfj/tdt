# E187 Fixed30

[事前固定](PROTOCOL.md)・[議事録](../E186-rank-width-20261231/DEBATE_E187.md)・[結果](REPORT.md)

## 再現

基点 b9aeac19ec9f327df28993ba7f2120cb2a3179e9 の E168、169、173〜186、tdt_mnist を保持する。Python 3.12、NumPy 2.3.5、CPU版 torch 2.9.1、torchvision 0.24.1。E176でSHA固定した展開済みMNIST訓練画像とラベルを tdt_mnist/data/MNIST/raw に置く。公式val/test、BP、STE、GPUは使わない。assertを有効にして別の作業先で実行する。

```bash
mkdir ../e187-replay
cp PROTOCOL.md *.py ../e187-replay/
cd ../e187-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -eo pipefail
python entry.py setup 2>&1 | tee setup.log
python entry.py bench 2>&1 | tee bench.log
# B.json・split.gz と実装、事前テスト証拠をコミット
python entry.py train 2>&1 | tee train.log
python entry.py verify 2>&1 | tee verify.log
cp budget.json frozen-wall.json
cp cpu.json frozen-cpu.json
sha256sum freeze.json
# 全軌跡、B番号、診断対象、コード、検査ログをコミットした後だけ進む
python entry.py audit 2>&1 | tee audit.log
python entry.py report 2>&1 | tee report.log
```


setupは絶対パス指定で専用テストを実行し、そのSHAを出力する。E186のT8/T4と3層で比較し、T4がT8の先頭4辺と一致することを検査する。benchは各方式でseed5000を3回暖機後に破棄し、初期化し直して6試行を測る。実行順は奇数seedでT4先行、偶数でT8先行。各30秒の実時間に前処理、基底logits、BClipと代表符号計算、辺実測、採択・更新、メモリ記録を含む。圧縮保存と検算は総予算に含む。起動時に残り時間を予約、成功時に精算。budget.jsonは壁時計、cpu.jsonはプロセスCPU秒。ホストの負荷で時間断面の試行数は変わる。

## 検算

保存値を使用する場合、同じ環境でE187ディレクトリから次を実行する。

```bash
python -c "import report; report.verify(); report.main()"
```

各軌跡の第一試行は実際のforwardも再実行。全試行で入力バッチハッシュを照合して物理辺プールを再生成し、保存された代表順位からの抽出、採択と状態ハッシュを検算する。第2試行以降のBClipと通常実測、B監査は保存値を使う。

## ファイル

- split.gz と logitsNN.gz はgzip解凍後 np.load。Bは親別監査ID、poolは更新ID。logitsは方式別監査値と試行数、正解ラベル。history.jsonのoverlapは元ID一致数、生画像一致数、分母。allは既知利用履歴、auditは過去監査、audit186はE186監査。selected182_186は保存済み断面までの更新標本。selection-history.jsonは保存済みの過去P、X、YとE180〜186のログから復元した選定標本の和集合との照合。
- runNN.gz はgzip圧縮JSON。NNはseed−187005。runsのstepsは締切をまたぐ試行も含む。edgesは層、受け手、送り手、作用符号。rankは一意128辺の代表符号付き候補ID。pickとwinは0始まりの有向候補ID、256は無更新。counts、loss、rescue、gain、scoreはpick順の純増、喪失、救済、平均margin改善、代理得点。secondsは前処理・候補生成、選抜と基底logits、通常辺実測、決定・更新の順。diagは断面ごとの試行数。
- attempts.csv は1始まり。deficitはdrawの受け手内の局所不足。shortはプール不成立。snapshots.csv は親別断面。tは秒、sは試行、aは受理。netは初期からの正解純増、harmは初期正解喪失、reharmは一度救済された初期誤答が時系列断面で再悪化した画像数。CE改善は初期−現在、margin改善は現在−初期。distinctとmaxshareは各試行の受け手数と最多受け手比率の和。固有数は親ごと。checks.json は未到達と不足。results.json は主要集計、判定、監査ファイルSHA。未到達のある方式の当該合計は生成しない。

- intervals.csv は全16本共通で到達した同種断面間の増分と区間末CE・margin・正解数を示す。reharmは累積再悪化の新規分。remaining1/7/13は各層の合法ゼロ物理辺残数で snapshots.csv に記載。crossings.csv は監査した断面で初めて閾値以上を観測した状態の完了時刻。空欄は未観測、fellはその後に下回ったか。全試行の初到達時刻は不明。
- 検算のみの実行はCSV等を再生成するため別のコピーで行う。保存済みBロジットを再生成する場合は同環境のコピーで `python -c "import steps; steps.audit()"`。異なるCPU・ライブラリでは浮動小数点の差が生じ得る。
