# E171 CPU replay

基点は mssfj/tdt の 6b3486a93651bf3321f8b559bf0f5904705740a4。事前条件 a4a7c1a434b837dadfb6d43eb49f719b429d5343、提出凍結 9810d9fecf0bc9974e648b9308ca9ded020162d4。使用した Python、NumPy の版は freeze.json にある。ネット接続、学習、GPUは不要。

このディレクトリから保存結果を変更せず再現する。

```bash
mkdir ../e171-replay
cp PROTOCOL.md run.py test.py ../e171-replay/
cd ../e171-replay
python test.py
python run.py freeze
python run.py evaluate
cmp loss.npy ../E171-order-20261230/loss.npy
```

入力は同じリポジトリの E169-selection-20261230/results と E170-receiver-allocation-20261230。提出時はE169の frozen.json のみ読み、E170の入力ハッシュで照合。既知Aの再測定はしない。評価時に A.npy、oracle.json、E170の提出を確認。既存ファイルを補完しない。

- ids.npy.gz は gzip 展開後 np.load。軸は単位9、反復1000、方式13、選択ID16。loss.npy は反復1000、方式13、単位9の順。軸名は freeze.json。
- coverage.json は単位別の利用可能符号と固定16辺で変更可能な本数。反対符号がない辺はそのまま。gate.json にA観測数と判定を記録。
- summary.csv は単位別期待値、時期別と全体の合計、対Uniform・対IDminus差、合計の標準偏差と5/50/95百分位、Uniformとの差の百分位。反復番号で対応させた差であり、信頼区間ではない。
- IDminus/plus/score/uniform は同じ16辺で負優先・正優先・S順位優先・利用可能符号一様。Uminus/Uniform は同じ無作為16辺で負優先・利用可能符号一様。Receiver/Within/Both は受け手順のみ・各受け手内の辺順のみ・両方のシャッフル。Balanced は混成内だけの均等巡回。S64/R64 は出自別のID順、FairS は全範囲から物理辺重複禁止のS順。
