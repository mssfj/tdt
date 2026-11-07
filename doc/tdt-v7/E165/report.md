# E165：E164分類マージン32辺と感度方式の各1時間CPU比較

実施日：2026-11-07。E164の保存済みCPU実装を基に、seed0/1 × 2方式を各3,600秒、同じCPU affinity 0,1・PyTorch 2スレッドで順次実行。全4run完了。

| 検証精度 | マージン32辺 | 感度＋EMA/RMS |
|---|---:|---:|
| seed0 終端 |86.64%|88.78%|
| seed1 終端 |85.74%|88.20%|
| 終端の2seed平均 |86.19%|88.49%|
| seed0 観測最高（終端を含む） |86.82%|88.80%|
| seed1 観測最高（終端を含む） |85.90%|88.20%|

感度方式が終端で各seed +2.14/+2.46ポイント、平均+2.30ポイント。今回の1時間設定ではマージン方式の優位を確認できなかった。2seedの探索的結果であり一般的優越や収束限界を示さない。

## 固定条件と実装差

- 16線形層・99,954三値重み・幅81・7残差ブロック、RMSNorm/ReLU/A8、残差係数0.5。9×10入力。MNISTのtrain60kを分割seed5900でtrain50k/validation5k/未使用診断5kに分割。公式testによる評価は行わない。
- 対応seedで初期重みhashが一致。P256/S8192の非重複train batch、候補6本からS正解数で選択し、全train50kの正解数が厳密増加するとき採択。
- マージン方式はE164と同じ単辺の実測ヒンジマージン改善から上位40辺を作り、ちょうど32辺の6組合せをjoint forwardで採点。
- 感度側は有限差分CE・EMA/RMS・nested 1/2/4/8/16/32辺。ログのk=32は共有CLI引数であり、感度側を固定32辺に変更していない。
- 約60秒ごとにvalidation精度とlatest/best重みを保存。評価・保存も学習時計内。観測最高はこの間隔と終端で測った最高であり、全更新での最大精度ではない。検証結果を候補生成や採否へ戻していない。
- 3,600秒を越えた最後の候補試行はコミットせず除外。実測learning_secondsは除外試行終了までの約3,600〜3,602秒で、終端評価は予算外。
- E164と同じCPU FP32 suffix参照版。E71の段階的batch/半径・CE選択/独立CE guard、V7 GPUのBF16安定化suffix/CUDA Graphとは異なる。E71の97.64%と直接の再現比較ではない。
- 今回の依存環境：PyTorch 2.15.0+cpu、NumPy 2.5.4。過去E164のPyTorch 2.10.0とは異なり、60秒の過去数値を今回環境で再実行した比較ではない。
- データNPZは公式Keras配布元 https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz から取得。ファイルSHA256はprotocol.jsonに保存。E164のNPZとはファイルhashが異なり、旧データとの配列単位照合はしていない。今回の全方式は同じファイルを使用。

## 成果物と確認

[artifacts.zip](artifacts.zip) に元コード、長時間用コード、実行ラッパー、固定条件、環境、全候補JSON・ログ・検証曲線・best/latest/終端重み・ファイル別SHA256を保存。元MNISTデータと仮想環境は含めない。

対応seedの初期hash、train/val件数、全コミット試行の時刻上限、採択train増分の加算一致、ZIP CRCを照合。終端モデルの独立forward再評価は未実施。

再現例：ZIPを展開しtorch/numpy環境で `python source/long_comparison.py --mnist /path/to/mnist.npz --mode margin --combo-size 32 --seed 0 --seconds 3600 --threads 2 --out results/new_seed0_margin.json`。感度側は `--mode sensitivity`。同じCPU pairで順番に実行し既存成果物を上書きしない。

原比較：[E164](../E164/report.md)。機械可読集計：[summary.csv](summary.csv)。ZIP SHA256：[SHA256SUMS.txt](SHA256SUMS.txt)。
