# E160 実装前確認（2026-10-07）

基点: dev / 21910b6a9527c15c17c4c668befdc99d6d239fe6。開始時 git status は空。
適用される AGENTS.md は存在しない。追跡ファイルを検索し E159 より後の番号および v7 は未使用と確認、E160 を割当。

## 確認できた現行仕様

- 0始まりの16線形層: 0=(81,90)、1〜14=(81,81)、15=(10,81)、計99,954重み。
- 固定 α=1/sqrt(fan_in×2/3)、バイアスなし。0入力射影、(1,2)…(13,14)の7残差ブロック、15がlogit。
- 各ブロック: h ← h + 0.5 Linear(A8(ReLU(Linear(A8(RMSNorm(h))))))。
  RMSNorm は最終次元の二乗平均+1e-8。最後は Linear(A8(RMSNorm(h)))。
- A8 は例・線形層ごとの absmax/127、ties-to-even の丸め、int8コードからFP32へ復号。
  RMSNormもA8も例間結合なし。ただし同じ例の座標間には結合がある。
- MNIST train元60,000例をseed5900のrandpermで validation=[:5000]、train=[5000:55000]、diagnostic=[55000:]。
  adaptive_avg_pool2d(9,10)、(x/255−.1307)/.3081。公式testは使用しない。
- 通常 model_forward/model_trace はFP32 F.linear。提案 stable_suffix はA8整数コード×三値コードのBF16積/FP32累算を後でスケールする別関数。
- VectorEngine: radius .01×max(RMS(線形出力),.1)の±座標差分→例別CE感度→α×感度ᵀ入力/B。
  MomentVectorEngine: EMA .9、二次 .99、bias correction、分母epsilon1e-8→合法隣接遷移順位→nested 1/2/4/8/16/32。
- E159: S8192精度選択、同点は候補順、全train50000厳密精度guard（同数棄却）。歴史的moment_controlのCE選択・CE採否とは別。
- checkpoint: codes(int8 flat), scales(16), config, step、任意evidence(first/second/t)、data_rng、validation等。
- スクリプト本体は __main__ で保護。experiment_v59 import は環境変数設定を行い torchvision とSTE定義をimportするが学習は実行しない。
  v7はSTEクラスを使用しない。既存GPUエンジン構築にはwarmup/CUDA Graph作成が伴う。
- E128/E141/E148の形状依存、E134の選択取り逃し、E135の費用、E149〜154の相互作用/有限差分不一致、E159の再現不成立を確認。

## 再利用箇所

activation_quantization、initial/SHAPES/OFF、model_forward/model_trace、通常suffix、MomentVectorEngine（GPUのSおよびnestedのみ）、既存nested/strictと同じ選択・採否規則。
通常forward基準で注入を行う。安定化suffixを有限応答に流用しない。

## 追加実装箇所

v7専用の一般化された通常forward/traceと注入、到達集合、応答表と採点、oracleから分離した候補生成、通常forward監査、共通guard、CLI、試験と証跡。
コードは tdt_mnist/v7、結果は既存ignore下 results/v7-e160、文書は doc/tdt-v7 に分離。

環境: RTX5060Ti 16GiB、既存GPUプロセスなし、MNISTローカルあり、学習済みcheckpointなし。
初回は既存initial(seed)の親を生成しSHA256を保存する。復元0バイト、再学習による親作成なし。
E159 ZIP復元だけでも5.14GiB、保持約10.29GiB必要なので初期診断では取得しない。
学習済み状態の確認は復元READMEに従う別の後続実行とする。
