# E156：未整理課題の確認実験

固定時間の終端検証精度が主。固定試行/CE-best/各試行の詳細はsummary.jsonとruns以下に保存。条件の詳細は事前プロトコルを参照。

|task|activation|stage|seed|generator|guard|accuracy%|parent gain pp|steps|accepted/ties|seconds|96 coverage|
|---|---|---|---:|---|---|---:|---:|---:|---|---:|---|
|mnist_fresh|relu|fresh|3|pair_rms|tie_ce|9.52|+3.900|130|69/4|121.00|True|
|mnist_fresh|relu|fresh|3|nested|strict|86.70|+81.080|181|156/0|120.35|True|
|mnist_fresh|relu|fresh|3|nested|tie_ce|87.56|+81.940|182|164/4|120.52|True|
|mnist_fresh|relu|fresh|3|pair_rms|strict|9.38|+3.760|133|65/0|120.10|True|
|mnist_fresh|relu|fresh|4|nested|strict|86.78|+77.060|197|177/0|120.48|True|
|mnist_fresh|relu|fresh|4|nested|tie_ce|88.48|+78.760|197|180/2|120.09|True|
|mnist_fresh|relu|fresh|4|pair_rms|strict|12.22|+2.500|131|48/0|120.67|True|
|mnist_fresh|relu|fresh|4|pair_rms|tie_ce|12.74|+3.020|131|47/3|120.30|True|
|mnist_fresh|relu|fresh|5|nested|tie_ce|86.92|+75.940|187|176/1|120.13|True|
|mnist_fresh|relu|fresh|5|pair_rms|strict|19.12|+8.140|131|105/0|120.65|True|
|mnist_fresh|relu|fresh|5|pair_rms|tie_ce|18.02|+7.040|131|101/3|120.71|True|
|mnist_fresh|relu|fresh|5|nested|strict|86.78|+75.800|186|164/0|120.58|True|
|mnist_fresh|leaky01|fresh|3|nested|strict|87.52|+82.220|186|161/0|120.05|True|
|mnist_fresh|leaky01|fresh|3|nested|tie_ce|87.16|+81.860|188|164/3|120.45|True|
|mnist_fresh|leaky01|fresh|3|pair_rms|strict|10.58|+5.280|131|87/0|120.69|True|
|mnist_fresh|leaky01|fresh|3|pair_rms|tie_ce|10.92|+5.620|131|87/2|120.97|True|
|mnist_fresh|leaky01|fresh|4|nested|tie_ce|84.84|+73.540|186|157/1|120.59|True|
|mnist_fresh|leaky01|fresh|4|pair_rms|strict|13.28|+1.980|131|45/0|120.85|True|
|mnist_fresh|leaky01|fresh|4|pair_rms|tie_ce|13.28|+1.980|131|45/0|120.52|True|
|mnist_fresh|leaky01|fresh|4|nested|strict|85.16|+73.860|187|157/0|120.39|True|
|mnist_fresh|leaky01|fresh|5|pair_rms|strict|23.76|+12.300|131|117/0|121.24|True|
|mnist_fresh|leaky01|fresh|5|pair_rms|tie_ce|24.52|+13.060|131|119/1|121.03|True|
|mnist_fresh|leaky01|fresh|5|nested|strict|86.72|+75.260|182|158/0|120.70|True|
|mnist_fresh|leaky01|fresh|5|nested|tie_ce|86.40|+74.940|174|160/4|120.36|True|
|synthetic|relu|fresh|3|pair_rms|tie_ce|12.76|+1.300|122|51/5|120.66|True|
|synthetic|relu|fresh|3|nested|strict|33.26|+21.800|164|128/0|120.61|True|
|synthetic|relu|fresh|3|nested|tie_ce|34.36|+22.900|166|131/1|120.50|True|
|synthetic|relu|fresh|3|pair_rms|strict|12.74|+1.280|121|53/0|120.69|True|
|synthetic|relu|fresh|4|nested|strict|33.64|+22.780|167|132/0|120.54|True|
|synthetic|relu|fresh|4|nested|tie_ce|34.12|+23.260|179|144/3|120.58|True|
|synthetic|relu|fresh|4|pair_rms|strict|11.50|+0.640|123|37/0|120.65|True|
|synthetic|relu|fresh|4|pair_rms|tie_ce|11.80|+0.940|122|48/6|120.88|True|
|synthetic|relu|fresh|5|nested|tie_ce|34.32|+25.520|170|141/4|120.45|True|
|synthetic|relu|fresh|5|pair_rms|strict|10.50|+1.700|123|53/0|120.25|True|
|synthetic|relu|fresh|5|pair_rms|tie_ce|10.26|+1.460|125|64/8|120.19|True|
|synthetic|relu|fresh|5|nested|strict|35.82|+27.020|185|147/0|120.35|True|
|synthetic|leaky01|fresh|3|nested|strict|36.52|+25.100|198|137/0|120.48|True|
|synthetic|leaky01|fresh|3|nested|tie_ce|36.86|+25.440|197|158/2|120.25|True|
|synthetic|leaky01|fresh|3|pair_rms|strict|12.44|+1.020|134|57/0|120.72|True|
|synthetic|leaky01|fresh|3|pair_rms|tie_ce|13.30|+1.880|134|75/6|120.50|True|
|synthetic|leaky01|fresh|4|nested|tie_ce|36.40|+25.300|198|155/0|120.66|True|
|synthetic|leaky01|fresh|4|pair_rms|strict|12.48|+1.380|134|52/0|120.58|True|
|synthetic|leaky01|fresh|4|pair_rms|tie_ce|12.48|+1.380|134|48/3|120.72|True|
|synthetic|leaky01|fresh|4|nested|strict|36.40|+25.300|196|154/0|120.65|True|
|synthetic|leaky01|fresh|5|pair_rms|strict|10.10|+1.340|135|56/0|120.86|True|
|synthetic|leaky01|fresh|5|pair_rms|tie_ce|10.98|+2.220|134|62/2|120.04|True|
|synthetic|leaky01|fresh|5|nested|strict|36.90|+28.140|198|161/0|120.24|True|
|synthetic|leaky01|fresh|5|nested|tie_ce|36.88|+28.120|198|150/2|120.61|True|

mnist_fresh/leaky01/fresh: ('nested', 'tie_ce') vs ('nested', 'strict'): 平均 -0.3333pp、seed差 [-0.36, -0.32, -0.32]、別形状平均 -0.3400pp。探索基準 False、全6走96試行到達 True。

mnist_fresh/leaky01/fresh: ('pair_rms', 'strict') vs ('nested', 'strict'): 平均 -70.5933pp、seed差 [-76.94, -71.88, -62.96]、別形状平均 -70.5800pp。探索基準 False、全6走96試行到達 True。

mnist_fresh/leaky01/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'strict'): 平均 -70.2267pp、seed差 [-76.6, -71.88, -62.2]、別形状平均 -70.2533pp。探索基準 False、全6走96試行到達 True。

mnist_fresh/leaky01/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'tie_ce'): 平均 -69.8933pp、seed差 [-76.24, -71.56, -61.88]、別形状平均 -69.9133pp。探索基準 False、全6走96試行到達 True。

mnist_fresh/leaky01/fresh: ('pair_rms', 'tie_ce') vs ('pair_rms', 'strict'): 平均 +0.3667pp、seed差 [0.34, 0.0, 0.76]、別形状平均 +0.3267pp。探索基準 True、全6走96試行到達 True。

mnist_fresh/relu/fresh: ('nested', 'tie_ce') vs ('nested', 'strict'): 平均 +0.9000pp、seed差 [0.86, 1.7, 0.14]、別形状平均 +0.8800pp。探索基準 True、全6走96試行到達 True。

mnist_fresh/relu/fresh: ('pair_rms', 'strict') vs ('nested', 'strict'): 平均 -73.1800pp、seed差 [-77.32, -74.56, -67.66]、別形状平均 -73.1933pp。探索基準 False、全6走96試行到達 True。

mnist_fresh/relu/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'strict'): 平均 -73.3267pp、seed差 [-77.18, -74.04, -68.76]、別形状平均 -73.3267pp。探索基準 False、全6走96試行到達 True。

mnist_fresh/relu/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'tie_ce'): 平均 -74.2267pp、seed差 [-78.04, -75.74, -68.9]、別形状平均 -74.2067pp。探索基準 False、全6走96試行到達 True。

mnist_fresh/relu/fresh: ('pair_rms', 'tie_ce') vs ('pair_rms', 'strict'): 平均 -0.1467pp、seed差 [0.14, 0.52, -1.1]、別形状平均 -0.1333pp。探索基準 False、全6走96試行到達 True。

synthetic/leaky01/fresh: ('nested', 'tie_ce') vs ('nested', 'strict'): 平均 +0.1067pp、seed差 [0.34, 0.0, -0.02]、別形状平均 +0.0933pp。探索基準 False、全6走96試行到達 True。

synthetic/leaky01/fresh: ('pair_rms', 'strict') vs ('nested', 'strict'): 平均 -24.9333pp、seed差 [-24.08, -23.92, -26.8]、別形状平均 -24.9533pp。探索基準 False、全6走96試行到達 True。

synthetic/leaky01/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'strict'): 平均 -24.3533pp、seed差 [-23.22, -23.92, -25.92]、別形状平均 -24.3733pp。探索基準 False、全6走96試行到達 True。

synthetic/leaky01/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'tie_ce'): 平均 -24.4600pp、seed差 [-23.56, -23.92, -25.9]、別形状平均 -24.4667pp。探索基準 False、全6走96試行到達 True。

synthetic/leaky01/fresh: ('pair_rms', 'tie_ce') vs ('pair_rms', 'strict'): 平均 +0.5800pp、seed差 [0.86, 0.0, 0.88]、別形状平均 +0.5800pp。探索基準 True、全6走96試行到達 True。

synthetic/relu/fresh: ('nested', 'tie_ce') vs ('nested', 'strict'): 平均 +0.0267pp、seed差 [1.1, 0.48, -1.5]、別形状平均 -0.0067pp。探索基準 False、全6走96試行到達 True。

synthetic/relu/fresh: ('pair_rms', 'strict') vs ('nested', 'strict'): 平均 -22.6600pp、seed差 [-20.52, -22.14, -25.32]、別形状平均 -22.6800pp。探索基準 False、全6走96試行到達 True。

synthetic/relu/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'strict'): 平均 -22.6333pp、seed差 [-20.5, -21.84, -25.56]、別形状平均 -22.6667pp。探索基準 False、全6走96試行到達 True。

synthetic/relu/fresh: ('pair_rms', 'tie_ce') vs ('nested', 'tie_ce'): 平均 -22.6600pp、seed差 [-21.6, -22.32, -24.06]、別形状平均 -22.6600pp。探索基準 False、全6走96試行到達 True。

synthetic/relu/fresh: ('pair_rms', 'tie_ce') vs ('pair_rms', 'strict'): 平均 +0.0267pp、seed差 [0.02, 0.3, -0.24]、別形状平均 +0.0133pp。探索基準 False、全6走96試行到達 True。

探索基準は統計的有意差検定ではない。基準未達はこの条件で支持なし、効果不存在の証明ではない。MNIST新分割には旧学習で見た画像があり、独立データとはしない。合成課題と活性化変更は一般性の限定的確認。固定時間・固定試行数で結論が異なる場合は分けて解釈する。
