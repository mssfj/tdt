# E178 16候補から1辺への転移

[議事録](../E177-clip-20261230/DEBATE_E178.md)・[事前条件](PROTOCOL.md)・[報告](REPORT.md)

## 再集計
このディレクトリで Python 3.12 と NumPy 2.3.5 を使用し、最適化を無効にして python testgate.py、python report.py、python verify.py を実行する。保存済みの親やMNISTを読み込まずに検算できる。出力は report.log、verify.log と比較する。verify.py は全乱数提出を再生成し、別の順位計算で採択と判定を検査する。さらに参考用に一様抽出の期待値を組合せで計算する。判定は事前指定1000回の有限平均を使う。

## 再実行
基点 c8e88dd042c1529e88d9235aca87fed3e6921c5f の E168、169、173〜177、tdt_mnist と本フォルダが必要。torch 2.9.1+cpu、torchvision 0.24.1+cpu。展開済みMNIST訓練画像とラベルを tdt_mnist/data/MNIST/raw に用意し、E176で固定したSHAと自動照合する。中後期親の復元は不要。次はこのディレクトリから、計上を独立させた新規作業先を使う手順。

```bash
mkdir ../e178-replay
cp *.py PROTOCOL.md ../e178-replay/
cd ../e178-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test.py
python testgate.py
python study178.py submit
sha256sum freeze.json
# 提出一式を保存
python study178.py accept
python verify.py
sha256sum lock.json
# 採択とB番号を保存
python study178.py audit
python report.py
python verify.py
```

budget.json は各コマンドの開始時に残秒を予約し終了時に精算する。三段階の合計600秒。命令セットやCPU負荷による数値や時間の差はあり得る。起動し直して結果を選ばない。

## 記録形式
- split.gz は親ごとに3層共有の画像番号 P、C、B。history.json は親指紋、クラス別抽出前後残数、保存済み E168/169/173/175/176/177 の全使用集合・監査集合との重複（元ID数、生画像数、分母）。E170〜172と174は再利用。以前の全実験を網羅したものではない。
- .gz は gzip 解凍後 np.load。rows.json は単位順、親、遷移ID表、境界と無作為位置、半径とδ。scores.gz は BClip、BRaw、RClip、P全体の予測マージン和、予測純救済数、FairS費用。ids0〜2.gz は16単位ずつ、各単位 BClip、BRaw、RClip、Cross、FairS、一様1000行の順。
- decisions.gz は P/C の全遷移×例別正解変化 d、平均マージン変化 gain、採択ID chosen（256は無更新）、全候補評価秒数 seconds、反復時計 times。times は単位×反復×方式（BClip、FairS、直接）×区間（選定、P採択込み、C採択込み）の秒数。直接の採択込み欄は非該当の0。clocks.npy は単位別中央値ms。
- audit.zip の a00.gz〜a47.gz はB正解指標変化と平均CE減少、秒数。results.json は監査SHA、各群の合計と判定。units.csv は単位・方式別、一様は1000回平均。metrics.npz は各提出の全指標。loss は候補集合の取り逃し。best は提出内の最高B増分。agree は符号込みP/C同一選択（両無更新も含む）。net は採択後B純増、gap はbestとの差、reject は拒否、positive/negative はB純増の正負、rescue/harm は正誤が変わった例数、ce は平均CE減少、in_sample は採択標本の正解増分。無更新により負のbestを上回るとgapは負になる。全体での率や平均は合計を48で割る。
- 一様抽出の厳密な参考計算は128物理辺から16辺を選び各符号を等確率で引く。ある候補が最高順位になる組合せ数を、同じ物理辺を除く127辺の下位符号数（0/1/2）から15辺分数え、全組合せ数で割る。採択条件を満たさない最高候補は無更新へ写す。
