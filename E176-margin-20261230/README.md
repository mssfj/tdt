# E176 Margin の初期親再現検証

[事前条件](https://github.com/mssfj/tdt/commit/452e4dad77e5d56aca634952bdc5a61ed4b526ef)・[討議](DISCUSSION.md)・[結果](REPORT.md)。基点 8b394819342d774d0aa820da2d6567ed4da56642。公式 validation/test、GPU、勾配法、重み学習は使用しない。

## 再集計

同じリポジトリ内のこのディレクトリで python check176.py 、python report.py、python verify.py を実行する。NumPy だけで提出の指紋、全方式の物理辺重複、決定的3方式の順位、全監査の取り逃しと判定を再確認できる。ログと比較する。Python 最適化で assert を無効化しない。

## CPU 再実行

別ディレクトリを使用する。E168、169、173、174、175 と tdt_mnist が必要。E169 results/env.json と同じ展開済み MNIST train 画像・ラベルを tdt_mnist/data/MNIST/raw に用意する。Python 3.12、torch 2.9.1 CPU、torchvision 0.24.1 CPU、NumPy 2.3.5、curl。既存の E173 parents がある場合は restore.py の代わりに ln -s ../E173-transfer-20261230/parents parents で共有できる。親ファイル SHA はコード内で確認する。

```bash
mkdir ../e176-replay
cp *.py PROTOCOL.md ../e176-replay/
cd ../e176-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python ../E173-transfer-20261230/restore.py
python test176.py
python check176.py
python run176.py freeze
sha256sum freeze.json
# 提出と指紋を保存してから監査
python run176.py audit
python report.py
python verify.py
```

計上対象は freeze と audit の起動から終了まで。budget.json は起動時に残秒を予約し正常終了で精算する。途中終了は HOLD とし、同じディレクトリでのやり直しを禁止する。時刻と CPU 演算の差により指紋の一致は保証されない。

## 記録

- rows.json は実行順の親・証拠履歴・遷移ID対応表と3回の時計（秒、Margin/FairS/直接の列順）。split.gz は親ごとの P/A 元ID。history.json は過去Aと重なる元ID数、生画像数、分母の順。saved は保存済み監査の和集合、union は E160 計画分も含む。
- sub0.gz〜sub6.gz は各6単位の ids、予測 d、gain、delta、table、FairS cost。各単位の提出は Margin、Cross、FairS、MarginShuffle 1000行、Uniform 1000行の順。全 .gz は gzip 解凍後 np.load 形式。
- audit.zip の a00.gz〜a41.gz に通常評価の例別 d、平均CE改善、秒数。loss.npy は単位×提出の取り逃し、units.csv の vs は Margin から対照を引いた値。gate.json に親・層別結果と監査SHA。
