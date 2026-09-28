# E153：未整理課題の確認実験

固定時間の終端検証精度が主。固定試行/CE-best/各試行の詳細はsummary.jsonとruns以下に保存。条件の詳細は事前プロトコルを参照。

|task|activation|stage|seed|generator|guard|accuracy%|parent gain pp|steps|accepted/ties|seconds|96 coverage|
|---|---|---|---:|---|---|---:|---:|---:|---|---:|---|
|mnist_old|relu|early|0|nested|strict|94.64|+0.500|256|45/0|180.30|True|
|mnist_old|relu|early|0|pair_original|strict|94.22|+0.080|193|32/0|180.87|True|
|mnist_old|relu|early|0|pair_rms|strict|94.26|+0.120|193|29/0|180.82|True|
|mnist_old|relu|early|0|pair_raw|strict|94.42|+0.280|194|36/0|180.99|True|
|mnist_old|relu|early|0|pair_accuracy|strict|94.24|+0.100|168|50/0|180.12|True|
|mnist_old|relu|early|1|pair_original|strict|93.92|+0.320|186|31/0|180.66|True|
|mnist_old|relu|early|1|pair_rms|strict|93.72|+0.120|191|25/0|180.06|True|
|mnist_old|relu|early|1|pair_raw|strict|93.76|+0.160|198|26/0|180.46|True|
|mnist_old|relu|early|1|pair_accuracy|strict|93.98|+0.380|181|24/0|180.94|True|
|mnist_old|relu|early|1|nested|strict|94.04|+0.440|287|47/0|180.27|True|
|mnist_old|relu|early|2|pair_rms|strict|93.88|+0.420|199|52/0|180.19|True|
|mnist_old|relu|early|2|pair_raw|strict|93.80|+0.340|199|55/0|180.10|True|
|mnist_old|relu|early|2|pair_accuracy|strict|93.80|+0.340|181|34/0|180.52|True|
|mnist_old|relu|early|2|nested|strict|93.82|+0.360|289|56/0|180.60|True|
|mnist_old|relu|early|2|pair_original|strict|93.76|+0.300|199|58/0|180.61|True|
|mnist_old|relu|middle|0|pair_original|strict|96.70|+0.120|199|23/0|180.19|True|
|mnist_old|relu|middle|0|pair_rms|strict|96.80|+0.220|199|22/0|180.66|True|
|mnist_old|relu|middle|0|pair_raw|strict|96.76|+0.180|199|28/0|180.92|True|
|mnist_old|relu|middle|0|pair_accuracy|strict|96.64|+0.060|181|23/0|180.84|True|
|mnist_old|relu|middle|0|nested|strict|96.74|+0.160|287|24/0|180.15|True|
|mnist_old|relu|middle|1|pair_rms|strict|97.24|+0.340|199|31/0|180.36|True|
|mnist_old|relu|middle|1|pair_raw|strict|97.10|+0.200|196|25/0|180.95|True|
|mnist_old|relu|middle|1|pair_accuracy|strict|97.10|+0.200|171|33/0|180.28|True|
|mnist_old|relu|middle|1|nested|strict|97.10|+0.200|268|35/0|180.50|True|
|mnist_old|relu|middle|1|pair_original|strict|97.12|+0.220|191|26/0|180.05|True|
|mnist_old|relu|middle|2|pair_raw|strict|96.82|+0.140|196|18/0|180.61|True|
|mnist_old|relu|middle|2|pair_accuracy|strict|96.76|+0.080|181|20/0|180.61|True|
|mnist_old|relu|middle|2|nested|strict|96.76|+0.080|290|19/0|180.57|True|
|mnist_old|relu|middle|2|pair_original|strict|96.70|+0.020|200|17/0|180.91|True|
|mnist_old|relu|middle|2|pair_rms|strict|96.74|+0.060|199|19/0|180.19|True|
|mnist_old|relu|late|0|pair_rms|strict|97.14|-0.080|199|15/0|180.65|True|
|mnist_old|relu|late|0|pair_raw|strict|97.24|+0.020|199|11/0|180.76|True|
|mnist_old|relu|late|0|pair_accuracy|strict|97.24|+0.020|181|19/0|180.04|True|
|mnist_old|relu|late|0|nested|strict|97.18|-0.040|289|12/0|180.16|True|
|mnist_old|relu|late|0|pair_original|strict|97.28|+0.060|200|10/0|180.89|True|
|mnist_old|relu|late|1|pair_raw|strict|97.44|+0.020|200|13/0|180.81|True|
|mnist_old|relu|late|1|pair_accuracy|strict|97.40|-0.020|181|11/0|180.14|True|
|mnist_old|relu|late|1|nested|strict|97.32|-0.100|290|13/0|180.50|True|
|mnist_old|relu|late|1|pair_original|strict|97.44|+0.020|200|15/0|180.79|True|
|mnist_old|relu|late|1|pair_rms|strict|97.34|-0.080|200|13/0|180.87|True|
|mnist_old|relu|late|2|pair_accuracy|strict|97.38|-0.020|180|18/0|180.30|True|
|mnist_old|relu|late|2|nested|strict|97.40|+0.000|286|19/0|180.04|True|
|mnist_old|relu|late|2|pair_original|strict|97.42|+0.020|199|9/0|180.50|True|
|mnist_old|relu|late|2|pair_rms|strict|97.42|+0.020|199|8/0|180.43|True|
|mnist_old|relu|late|2|pair_raw|strict|97.46|+0.060|199|14/0|180.21|True|

mnist_old/relu/early: ('pair_accuracy', 'strict') vs ('nested', 'strict'): 平均 -0.1600pp、seed差 [-0.4, -0.06, -0.02]、別形状平均 -0.1667pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/early: ('pair_original', 'strict') vs ('nested', 'strict'): 平均 -0.2000pp、seed差 [-0.42, -0.12, -0.06]、別形状平均 -0.2000pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/early: ('pair_raw', 'strict') vs ('nested', 'strict'): 平均 -0.1733pp、seed差 [-0.22, -0.28, -0.02]、別形状平均 -0.1867pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/early: ('pair_rms', 'strict') vs ('nested', 'strict'): 平均 -0.2133pp、seed差 [-0.38, -0.32, 0.06]、別形状平均 -0.2133pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/early: ('pair_rms', 'strict') vs ('pair_original', 'strict'): 平均 -0.0133pp、seed差 [0.04, -0.2, 0.12]、別形状平均 -0.0133pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/late: ('pair_accuracy', 'strict') vs ('nested', 'strict'): 平均 +0.0400pp、seed差 [0.06, 0.08, -0.02]、別形状平均 +0.0267pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/late: ('pair_original', 'strict') vs ('nested', 'strict'): 平均 +0.0800pp、seed差 [0.1, 0.12, 0.02]、別形状平均 +0.0800pp。探索基準 True、全6走96試行到達 True。

mnist_old/relu/late: ('pair_raw', 'strict') vs ('nested', 'strict'): 平均 +0.0800pp、seed差 [0.06, 0.12, 0.06]、別形状平均 +0.0800pp。探索基準 True、全6走96試行到達 True。

mnist_old/relu/late: ('pair_rms', 'strict') vs ('nested', 'strict'): 平均 +0.0000pp、seed差 [-0.04, 0.02, 0.02]、別形状平均 +0.0000pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/late: ('pair_rms', 'strict') vs ('pair_original', 'strict'): 平均 -0.0800pp、seed差 [-0.14, -0.1, 0.0]、別形状平均 -0.0800pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/middle: ('pair_accuracy', 'strict') vs ('nested', 'strict'): 平均 -0.0333pp、seed差 [-0.1, 0.0, 0.0]、別形状平均 -0.0400pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/middle: ('pair_original', 'strict') vs ('nested', 'strict'): 平均 -0.0267pp、seed差 [-0.04, 0.02, -0.06]、別形状平均 -0.0267pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/middle: ('pair_raw', 'strict') vs ('nested', 'strict'): 平均 +0.0267pp、seed差 [0.02, 0.0, 0.06]、別形状平均 +0.0267pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/middle: ('pair_rms', 'strict') vs ('nested', 'strict'): 平均 +0.0600pp、seed差 [0.06, 0.14, -0.02]、別形状平均 +0.0600pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/middle: ('pair_rms', 'strict') vs ('pair_original', 'strict'): 平均 +0.0867pp、seed差 [0.1, 0.12, 0.04]、別形状平均 +0.0867pp。探索基準 True、全6走96試行到達 True。

探索基準は統計的有意差検定ではない。基準未達はこの条件で支持なし、効果不存在の証明ではない。MNIST新分割には旧学習で見た画像があり、独立データとはしない。合成課題と活性化変更は一般性の限定的確認。固定時間・固定試行数で結論が異なる場合は分けて解釈する。
