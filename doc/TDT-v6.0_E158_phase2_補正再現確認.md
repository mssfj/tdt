# E158 phase2：統計継承・再構成と補正

計算費用込み固定終端の検証精度が主。CE-bestは補助。統計継承対照も共通の精度採否を使用し、歴史的CE採否を再現する比較ではない。

|stage|seed|arm|accuracy%|parent pp|steps|accepted|rebuild seconds|total seconds|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|late|6|rebuild|97.58|+0.100|248|12|25.78|180.51|
|late|6|corrected|97.56|+0.080|243|9|26.68|180.35|
|late|6|carry|97.44|-0.040|291|17|0.00|180.56|
|late|7|corrected|97.54|+0.060|244|11|26.66|180.50|
|late|7|carry|97.46|-0.020|291|17|0.00|180.44|
|late|7|rebuild|97.60|+0.120|250|14|25.78|180.20|
|late|8|carry|97.36|-0.100|297|18|0.00|180.40|
|late|8|rebuild|97.32|-0.140|257|15|25.71|180.37|
|late|8|corrected|97.46|+0.000|249|18|26.60|180.07|

late: corrected vs carry, mean +0.1000pp, seeds [0.12, 0.08, 0.1], alternate +0.0733pp, gate True.

late: corrected vs rebuild, mean +0.0200pp, seeds [-0.02, -0.06, 0.14], alternate +0.0000pp, gate False.

late: rebuild vs carry, mean +0.0800pp, seeds [0.14, 0.14, -0.04], alternate +0.0733pp, gate False.

各段階は別々に判定。3seedの探索基準であって統計的有意差ではない。新規親作成の費用は別記、比較走の再構成/補正費用は時計内。
