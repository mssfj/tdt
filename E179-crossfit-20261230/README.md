# E179 交差採択とPool512

[討議](../E178-accept-20261230/DEBATE_E179.md)・[事前条件](PROTOCOL.md)・[結果](REPORT.md)

## 集計の照合

Python 3.12、NumPy 2.3.5 を用い、このフォルダで最適化を無効にして python report.py、python verify.py の順で実行する。ログは report.log、verify.log。照合に学習データやGPUは不要。判定には固定した一様1000抽出の平均を使う。exact.json は参考の組合せ期待値で各単位の配列順は取り逃し、X採択純増、Y採択純増。128物理辺から16辺を選び符号を等確率で振る。各符号付き候補が最高となる確率は、残り127辺のうち下位符号を1つ又は2つ持つ辺から15辺を選ぶ符号付き組合せ数を総数で割って求める。無更新条件では利得0とする。

## CPU実測の再現

基点 e99e5c2ae319d36a89ffc9ca5457359896be846f の E168、169、173〜178、tdt_mnist が必要。torch 2.9.1+cpu、torchvision 0.24.1+cpu。展開済み MNIST train 画像・ラベルを tdt_mnist/data/MNIST/raw に置く。E176のSHAと照合する。既存結果を保護するためこのフォルダから別の作業先を用意する。

```bash
mkdir ../e179-replay
cp *.py PROTOCOL.md ../e179-replay/
cd ../e179-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test.py
python study179.py submit
sha256sum freeze.json
# 提出を保存
python study179.py accept
python verify.py
sha256sum lock.json
# 採択とB番号を保存
python study179.py audit
python report.py
python verify.py
```

budget.json は3段階の起動時に残秒を予約し終了時に精算する。同じ場所で再試行しない。600秒は各測定コマンドの壁時計の合計。環境によって数値や時間は変動し得る。計測対象外の単位を後から追加しない。

## ファイルと数値

- .gz は gzip 解凍後 np.load。split.gz は各親内の3層で共有するX・Y・B番号。history.json は既知親と新規親の指紋、抽出前後の残数、保存済みE168・169・173・175〜178との照合。all は選定・採択を含む、audit は監査のみ。元ID一致数、生画像一致数、分母の順。全履歴を網羅したものではない。
- rows.json は各単位の親・遷移ID・δ・境界位置・半径。scores.gz はBClip、BRaw、Cross用マージン和と純増、FairS費用、Pool得点pgと提出pool。ids0〜2.gz は各16単位の候補。各単位のX/YごとにBClip、BRaw、Cross、FairS、一様1000行の順。
- decisions.gz はX/Yの実測正解変化d、平均マージン変化gain、採択chosen（単位×選定標本×採択標本×提出、無更新256）、Pool採択pool、診断秒数seconds。times は単位×方向X/Y×反復×方式（BClip、FairS、直接）×区間（選定、同一採択込み、交差採択込み）の秒数。直接の採択込み0は対象外。pooltimes は単位×境界幅64/128×反復×区間（選定、採択込み）。results.json の ms と pool_ms は各中央値の平均ミリ秒。
- audit.zip 内の a00.gz〜a47.gz はB例別正解変化d、平均CE減少ce、計測秒数sec。results.json に監査SHA、判定、全体・親・層の合計、一様の合計推定値とモンテカルロ標準誤差。metrics.npz に提出別数値、units.csv に単位別集計。一様は1000回平均。XX等の先頭は選定標本、末尾は採択標本。cross と same は各2方向の単純平均。Poolは64、128順。
- loss は集合の取り逃し、net は採択後の正解純増、gap は提出内最高と採択純増との差、reject は無更新、rescue と harm は救済・悪化した例数、ce は平均CE減少、positive と negative は純増と純減の指標。全体での頻度・単位平均は合計を48で割る。
