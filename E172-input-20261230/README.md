# E172 入力強度と符号の分離

[事前固定](https://github.com/mssfj/tdt/commit/20d070ff1a35b43d7ef6b94bb01e55e9ec68a135) と [提出凍結](https://github.com/mssfj/tdt/commit/3334c31369fdfc53aeffd808efaff6f421e6d2c0) を経て既存 A を採点した。結果表は REPORT.md、単位別は summary.csv。

## CPU再現
E169〜171の同梱ファイルを利用する。E169のrestore.pyで検証済みparentsを準備し、tdt_mnist/data/MNIST/raw/train-images-idx3-ubyte に標準MNIST訓練画像を展開する。親と画像がない場合も保存済みfeatures.jsonを使う提出再現は可能。Python 3.12、NumPy 2.3.5、PyTorch 2.9.1 CPU、torchvision 0.24.1 CPU。E172のディレクトリから次を実行する。

```bash
mkdir ../e172-replay
cp PROTOCOL.md features.py cpu.py test.py ../e172-replay/
cd ../e172-replay
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
python features.py
python test.py
python cpu.py freeze
python cpu.py evaluate
cmp loss.npy ../E172-input-20261230/loss.npy
```

features.py は Network.forward の入力を再測定し、別実装の行列積・RMSNorm・量子化・残差計算と全要素照合する。9件とも一致しE170 CPUの保存非零数とも一致した。GPU保存のactive順位は初期13で24位置、中期13で61位置が異なり、上位集合の入れ替わりは各0、2件。GPU経路の生の入力値は保存されておらず原因を一意に判定できない。FP32積和や正規化の丸め差がA8境界で増幅される可能性がある。GPU版と同一との主張はしない。

ids.npy.gz はgzip展開後に np.load。軸は単位、反復、方式、16枠。loss.npy は反復、方式、単位。順序はfreeze.jsonに記載。データ取得を伴わない評価ではE171の凍結IDを使い、既知のA全件のSHAと集計を照合する。1000抽出は独立標本ではない。

## 解釈と次の計画
HighSは選択された入力の平均絶対値が1.1247、LowSは0.5647、WithinSは0.7988だった。強度差は作れたが取り逃しはHighS 6、受け手内無作為WithinS 6.075、入力番号昇順InputS 6、受け手内元ID順LocalIDS 4。入力強度の順位が偶然の並びより優れる証拠は乏しい。固定144枠で符号を変えられたのは33枠。HighMinusの1件差は初期層13のみ。IDplusの総3を新たな一般則として採用しない。

事前条件のうちIDplus以下を満たさずSTOP。同じ9件でこの系統の調整を続けない。次は別途、未使用初期化の履歴を照合し、新規4親を固定した時点で初中後期のcheckpoint採取規則と計算予算を登録する。親ごとに層1/7/13と複数の独立プールを対応付け、PとAを分離、A開封前に方式・提出・欠測処理を固定。親ごとの平均と実測時間を比較し、親を独立単位とする。未使用親の準備は今回未実施。
