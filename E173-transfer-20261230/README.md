# E173 CPU transfer

[事前計画](https://github.com/mssfj/tdt/commit/72c2d5713c5190cfcec9725bf68e07d76ebf7ac0) と [A採点前の全提出](https://github.com/mssfj/tdt/commit/d888d0b5969d677692b48f73ecf25b4a43683908)。Carbonの見解とAstraの留保はPROTOCOL.md参照。

## 再集計と再実行

このディレクトリで python report.py を実行する。NumPyのみで全監査から再集計できる。既存結果の監査ファイルを変更しない。再測定する場合は別コピーを用意し、同じ親ディレクトリにE168、E169、tdt_mnist、doc が必要。Python 3.12、torch 2.9.1 CPU、torchvision 0.24.1 CPU、NumPy 2.3.5 と curl。tdt_mnist/data/MNIST/raw/ には展開済みの標準train-images-idx3-ubyteとtrain-labels-idx1-ubyteを用意し、E169のSHAで照合する。公式test不要。

```bash
mkdir ../e173-replay
cp *.py PROTOCOL.md ../e173-replay/
cd ../e173-replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python restore.py
python test.py
python study.py freeze
# 提出SHAを保存してから実施
python study.py audit
python report.py
```

restore.py は E169 の配布物復元処理を用いる。環境間でFP32の境界差が生じ得る。再測定は新規予算を要する。budget.json は各プロセスの開始時に残枠を予約し、正常終了で実時間に精算。強制中断時は完了済みの監査だけを利用し、同じ実験のやり直しを許さない。

## 証跡

- freeze.json に元入力SHA、提出SHA、ライブラリ版。units.json の順番 j は0始まり。親の digest、checkpoint SHA、履歴 first/second/t のハッシュ、P感度費用、順位、各方式の追加選定秒を含む。初期はコード生成とゼロ履歴。中後期の配布バイナリとMNISTは再収録しない。
- submitted.gz は gzip 展開後 np.load。P は6×256、A は18×1024、ids は18×1005×16。先頭5行はIDplus、IDminus、HighS、MixS、FairS。残り1000行はUniform。Pの行番号はj//3。各IDは同じ単位のedges配列位置。
- a00.gz〜a17.gz は同じ形式。d は候補×1024の正解指標差、ce は各候補の平均CE減少、seconds は当該監査時間。units.csv の追加費は共有準備を除く。Uniformは1000回分を平均。共有区間は各方式行に反復記載しており合算しない。
- テストでCPU移植を既存VectorEngine.runの計算（CUDA専用mmをCPU FP32に置換）と照合した。GPUとのビット一致、実学習中の速度や精度、未使用親への移行は未検証。
