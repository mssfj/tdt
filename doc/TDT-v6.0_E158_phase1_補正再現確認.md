# E158 phase1：統計継承・再構成と補正

計算費用込み固定終端の検証精度が主。CE-bestは補助。統計継承対照も共通の精度採否を使用し、歴史的CE採否を再現する比較ではない。

|stage|seed|arm|accuracy%|parent pp|steps|accepted|rebuild seconds|total seconds|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|early|0|carry|94.16|+0.020|291|35|0.00|180.70|
|early|0|rebuild|94.74|+0.600|247|61|25.79|180.09|
|early|0|corrected|94.44|+0.300|244|45|26.75|180.38|
|early|1|rebuild|93.84|+0.240|248|55|25.77|180.60|
|early|1|corrected|94.28|+0.680|243|51|26.80|180.34|
|early|1|carry|93.92|+0.320|290|43|0.00|180.28|
|early|2|corrected|93.90|+0.440|243|42|26.86|180.11|
|early|2|carry|94.12|+0.660|290|42|0.00|180.11|
|early|2|rebuild|94.10|+0.640|248|66|25.83|180.57|
|late|0|rebuild|97.18|-0.040|248|12|25.82|180.64|
|late|0|corrected|97.38|+0.160|243|16|26.75|180.18|
|late|0|carry|97.22|+0.000|290|16|0.00|180.59|
|late|1|corrected|97.40|-0.020|243|14|26.80|180.76|
|late|1|carry|97.34|-0.080|290|20|0.00|180.44|
|late|1|rebuild|97.40|-0.020|248|7|25.79|180.35|
|late|2|carry|97.34|-0.060|290|13|0.00|180.68|
|late|2|rebuild|97.38|-0.020|247|14|25.81|180.32|
|late|2|corrected|97.46|+0.060|244|16|26.77|180.51|

early: corrected vs carry, mean +0.1400pp, seeds [0.28, 0.36, -0.22], alternate +0.1333pp, gate False.

early: corrected vs rebuild, mean -0.0200pp, seeds [-0.3, 0.44, -0.2], alternate -0.0467pp, gate False.

early: rebuild vs carry, mean +0.1600pp, seeds [0.58, -0.08, -0.02], alternate +0.1800pp, gate False.

late: corrected vs carry, mean +0.1133pp, seeds [0.16, 0.06, 0.12], alternate +0.1200pp, gate True.

late: corrected vs rebuild, mean +0.0933pp, seeds [0.2, 0.0, 0.08], alternate +0.0933pp, gate True.

late: rebuild vs carry, mean +0.0200pp, seeds [-0.04, 0.06, 0.04], alternate +0.0267pp, gate False.

各段階は別々に判定。3seedの探索基準であって統計的有意差ではない。新規親作成の費用は別記、比較走の再構成/補正費用は時計内。
