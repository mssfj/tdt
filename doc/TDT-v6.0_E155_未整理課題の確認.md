# E155：未整理課題の確認実験

固定時間の終端検証精度が主。固定試行/CE-best/各試行の詳細はsummary.jsonとruns以下に保存。条件の詳細は事前プロトコルを参照。

|task|activation|stage|seed|generator|guard|accuracy%|parent gain pp|steps|accepted/ties|seconds|96 coverage|
|---|---|---|---:|---|---|---:|---:|---:|---|---:|---|
|mnist_old|relu|early|0|nested|strict|94.64|+0.500|192|41/0|120.06|True|
|mnist_old|relu|early|0|nested|tie_ce|94.48|+0.340|188|43/5|120.50|True|
|mnist_old|relu|early|0|nested|tie_coin|94.42|+0.280|193|52/1|120.31|True|
|mnist_old|relu|early|1|nested|tie_ce|93.54|-0.060|193|40/5|120.73|True|
|mnist_old|relu|early|1|nested|tie_coin|93.96|+0.360|193|34/0|120.65|True|
|mnist_old|relu|early|1|nested|strict|93.96|+0.360|193|34/0|120.73|True|
|mnist_old|relu|early|2|nested|tie_coin|94.04|+0.580|193|40/3|120.76|True|
|mnist_old|relu|early|2|nested|strict|93.94|+0.480|192|46/0|120.05|True|
|mnist_old|relu|early|2|nested|tie_ce|93.90|+0.440|193|54/7|120.36|True|
|mnist_old|relu|middle|0|nested|tie_ce|96.66|+0.080|193|28/7|120.50|True|
|mnist_old|relu|middle|0|nested|tie_coin|96.86|+0.280|196|34/5|120.32|True|
|mnist_old|relu|middle|0|nested|strict|96.72|+0.140|201|17/0|120.36|True|
|mnist_old|relu|middle|1|nested|tie_coin|97.18|+0.280|202|28/1|120.46|True|
|mnist_old|relu|middle|1|nested|strict|97.10|+0.200|186|34/0|120.22|True|
|mnist_old|relu|middle|1|nested|tie_ce|97.12|+0.220|188|39/7|120.35|True|
|mnist_old|relu|middle|2|nested|strict|96.80|+0.120|178|14/0|120.54|True|
|mnist_old|relu|middle|2|nested|tie_ce|96.74|+0.060|182|32/8|120.57|True|
|mnist_old|relu|middle|2|nested|tie_coin|96.80|+0.120|181|14/0|120.63|True|
|mnist_old|relu|late|0|nested|tie_coin|97.24|+0.020|181|10/1|120.66|True|
|mnist_old|relu|late|0|nested|strict|97.16|-0.060|180|8/0|120.22|True|
|mnist_old|relu|late|0|nested|tie_ce|97.26|+0.040|179|19/9|120.27|True|
|mnist_old|relu|late|1|nested|strict|97.32|-0.100|193|13/0|120.68|True|
|mnist_old|relu|late|1|nested|tie_ce|97.34|-0.080|197|24/7|120.08|True|
|mnist_old|relu|late|1|nested|tie_coin|97.48|+0.060|182|14/3|120.28|True|
|mnist_old|relu|late|2|nested|tie_ce|97.50|+0.100|178|22/5|120.04|True|
|mnist_old|relu|late|2|nested|tie_coin|97.46|+0.060|181|19/1|120.72|True|
|mnist_old|relu|late|2|nested|strict|97.42|+0.020|182|17/0|120.08|True|

mnist_old/relu/early: ('nested', 'tie_ce') vs ('nested', 'strict'): 平均 -0.2067pp、seed差 [-0.16, -0.42, -0.04]、別形状平均 -0.1800pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/early: ('nested', 'tie_coin') vs ('nested', 'strict'): 平均 -0.0400pp、seed差 [-0.22, 0.0, 0.1]、別形状平均 -0.0267pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/late: ('nested', 'tie_ce') vs ('nested', 'strict'): 平均 +0.0667pp、seed差 [0.1, 0.02, 0.08]、別形状平均 +0.0467pp。探索基準 True、全6走96試行到達 True。

mnist_old/relu/late: ('nested', 'tie_coin') vs ('nested', 'strict'): 平均 +0.0933pp、seed差 [0.08, 0.16, 0.04]、別形状平均 +0.1000pp。探索基準 True、全6走96試行到達 True。

mnist_old/relu/middle: ('nested', 'tie_ce') vs ('nested', 'strict'): 平均 -0.0333pp、seed差 [-0.06, 0.02, -0.06]、別形状平均 -0.0267pp。探索基準 False、全6走96試行到達 True。

mnist_old/relu/middle: ('nested', 'tie_coin') vs ('nested', 'strict'): 平均 +0.0733pp、seed差 [0.14, 0.08, 0.0]、別形状平均 +0.0733pp。探索基準 True、全6走96試行到達 True。

探索基準は統計的有意差検定ではない。基準未達はこの条件で支持なし、効果不存在の証明ではない。MNIST新分割には旧学習で見た画像があり、独立データとはしない。合成課題と活性化変更は一般性の限定的確認。固定時間・固定試行数で結論が異なる場合は分けて解釈する。
