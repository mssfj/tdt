# E175 初期4親の確認

基点 [E174](https://github.com/mssfj/tdt/commit/73e16dd8be991ebea4e9155ed07899dacdc09c5b)。[事前条件](https://github.com/mssfj/tdt/commit/8694408b2fd3cf7b148b4e763ca434e42c1f8aab) と [提出固定](https://github.com/mssfj/tdt/commit/3c7432e99039892bbc196404779075b404f298b8)。判定と比較はREPORT.md、考察はDISCUSSION.md。CPU専用で、重み更新は行わない。

## 再現

保存結果を読み直す場合はこのフォルダで python report.py。再実験はリポジトリの同じ階層に新規ディレクトリを作る。E168、E169、E173、E174、tdt_mnistの基点ファイルが必要。E173の学習済み親ファイルは不要。E169のenv.jsonで固定したMNIST訓練画像・ラベルをtdt_mnist/data/MNIST/rawに展開する。Python 3.12、NumPy 2.3.5、torch 2.9.1 CPU、torchvision 0.24.1 CPU。

```bash
mkdir ../e175-replay
cp PROTOCOL.md *.py ../e175-replay/
cd ../e175-replay
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test175.py
python run175.py freeze
# 提出ファイルを保存してから監査
python run175.py audit
python report.py
python verify.py
```

## 記録形式

- choices.gz はgzip解凍後 np.load。P と A は4親ぶんの元ID。ids は12単位×2004提出×16遷移ID。各単位は親順、層1・7・13順。先頭4行はCross、Margin、Count、FairS、続く1000行がShuffle、残り1000行がUniform。
- rows.json は入力親digest、256遷移の対応表、FairS費用、単位別計時、同点記録。pred.gz は予測d、マージン和、δ、応答表、P64診断（予測、直接、注入、P256先頭）。
- a00.gz〜a11.gz に各候補のA正解指標差d、平均CE減少、秒数。loss.npy は単位×提出の取り逃し。units.csv の差はCrossから対照を引いた値。負がCross優位。異なるID数はCross提出中のMargin非採用数、異なる物理辺数は符号無視。
- history.json は除外記録と既知親digest、freeze.json は入力と提出の指紋、gate.json は監査ファイルSHA、判定と計時。budget.json は処理開始時に残額を確保し、終了時にCPU実行の壁時計で精算する。別CPUの丸め差と計時差はあり得る。
