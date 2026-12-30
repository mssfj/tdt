# E184 実測辺数の比較

[事前計画](PROTOCOL.md)・[議事録](../E183-accept-20261231/DEBATE_E184.md)・[結果](REPORT.md)

基点 07f0eeb4ad7ce6cae34b2ead64faa186109f3fb3 の E168、169、173〜183、tdt_mnist を保持する。Python 3.12、NumPy 2.3.5、CPU版 torch 2.9.1、torchvision 0.24.1。E176でSHA固定した展開済みMNIST訓練画像とラベルを tdt_mnist/data/MNIST/raw に置く。assertを有効にし、別の作業先で実行する。

```bash
mkdir ../e184-replay
cp PROTOCOL.md *.py ../e184-replay/
cd ../e184-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -eo pipefail
python entry.py setup | tee setup.log
python entry.py bench | tee bench.log
python entry.py train | tee train.log
python entry.py verify | tee verify.log
sha256sum freeze.json
# コード、全軌跡、診断対象、B番号、freeze.jsonを別コミットに保存した後に進む
python entry.py audit | tee audit.log
python entry.py report | tee report.log
```

各プロセス起動時にbudget.jsonへ残時間を予約し終了時に精算する。setupは絶対パスを指定し、test.pyのSHAと実測候補IDを出力する。benchではseed5000で各方式3試行暖機、状態を破棄して6試行を計測。10秒・22秒断面の試行数はホスト負荷で変動する。必須記録の構築までを計時、時刻の付与・リスト追加・ファイル保存と仮採択集計も総予算に含む。

保存済みの証拠を再検算する場合、同じ環境変数でこのフォルダから以下を実行。実測候補のforwardとlogitsは保存値を使い、候補再抽出、採択、状態再生、集計を検算する。

```bash
python -c "import report; report.verify(); report.main()"
```

- split.gz と logitsNN.gz はgzip解凍後 np.load。Bは親別監査ID、poolは更新ID。logitsは方式別監査値と試行数、正解ラベル。共通Bは全親のBを親順に連結。history.json のoverlapは元ID一致数、生画像一致数、分母。allは過去選定・監査等の和集合、auditは過去監査。
- runNN.gz はgzip圧縮JSON。NNはseed−184005。runsのstepsは全試行。edgesは層、受け手、送り手、作用符号。pickとwinは0始まりの候補ID、256は無更新。counts、loss、rescue、gain、scoreはpick順の純増、喪失、救済、平均margin改善、代理得点。diagは監査断面。
- attempts.csv は試行1始まり。prefixは先頭8辺の仮採択ID、extraは後半8辺によるP純増上積み。Top8ではprefixが実採択。periods.csvは22秒内の層別と試行番号別（1〜96、97〜192、193以降）。distinctは異なる受け手数、maxshareは最多受け手の辺数比。snapshots.csvとresults.jsonでは各断面での和。shortは不足、rejectは採択条件未達。
- snapshots.csv は親別断面。tは秒、sは試行、mは各時間内の小さい方の更新数に最初に達した時点。netは初期からの正解数差、harmは初期正解の喪失、reharmは共通断面で一度救済された初期誤答の再悪化画像数。CE改善は初期−現在、margin改善は現在−初期。固有数は親ごと。common.csvは共通Bの副診断。results.jsonは主要集計、判定、監査ファイルSHA。
