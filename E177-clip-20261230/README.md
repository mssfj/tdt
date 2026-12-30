# E177 B64-ClipMargin
[統合案](../E176-margin-20261230/DEBATE_E177.md)・[事前固定](https://github.com/mssfj/tdt/commit/2b6a93726235bfdfe68d9328bad671ea8f72b2f1)・[実測結果](REPORT.md)。基点 4ae81e3ad9516448dd2ad49b42b5d019d35261f3。E176と同一の親、P、遷移ID、候補生成、Uniform提出を使用する。初期36単位と中後期6単位を区別する。

## 保存結果の検証

このフォルダで Python 3.12、NumPy 2.3.5 を用い python testgate.py、python report.py、python verify.py、python summary.py の順に実行する。assert を有効にする。report.py は監査原本を変更せず、集計表を再生成する。

## 実測の再現

E168、169、173、174、175、176 と tdt_mnist が同じリポジトリに必要。E169 results/env.json のSHAに合うMNIST train画像・ラベルを tdt_mnist/data/MNIST/raw に展開する。torch 2.9.1+cpu、torchvision 0.24.1+cpu、curl を使う。既存の復元済み親がある場合は restore.py の代わりに ln -s ../E173-transfer-20261230/parents parents で共有できる。保存済み結果とは別の場所で実施する。

```bash
mkdir ../e177-replay
cp PROTOCOL.md *.py ../e177-replay/
cd ../e177-replay
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python ../E173-transfer-20261230/restore.py
python test.py
python testgate.py
python run.py freeze
sha256sum freeze.json
# 提出ファイルと指紋を保存し、続いて監査する
python run.py audit
python report.py
python verify.py
```

freeze と audit は合計600秒の壁時計で起動時に残額を確保し、終了時に精算する。同じ場所で再試行しない。CPU環境による時間・数値差はあり得る。E176の3方式と選択結果が一致しない場合は停止する。

## 証跡
- split.gz は親順の P と B の元画像番号。history.json の overlap は保存済み E168、169、173、175 の A との元ID、生画像一致数。E176 P/A はどちらもゼロ。すべての .gz は gzip 解凍後 np.load 形式。
- u00.gz〜u41.gz は各単位の提出 ids、時計 times（秒、BClip・FairS・直接）、P実測 actual（符号付きマージン変化）、正解指標変化 d、予測 dp、境界・無作為の変化予測 db/dr、境界・無作為の配列位置 b/r、親マージン m、半径 t、代理および実測の順位用得点 G/C と ga/ca、注入と単独64例の変化 inj/normal64。母集団の対応表は E176 rows.json。ids は freeze.json の names 順で末尾の Uniform のみ1000行。
- audit.zip 内の a00.gz〜a41.gz は B1024 の例別正解変化 d、平均CE減少、監査秒数。gate.json はそのSHAと親別・層別集計。loss.npz は各提出の取り逃し。units.csv は単位別、pairs.csv は代理と実測の比較、probes.csv は固定32辺の比較。順位相関は同値を平均順位とする Spearman、Cross は最終順、定数は欠測。clip の比較も mae、bias、maximum、different は飽和前の符号付き変化の誤差を表す。tie_flips は一致状態が変わった得点対の数。
