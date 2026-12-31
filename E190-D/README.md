# E190-D 固定親の生成・順位・採否診断

mssfj / tdt dev。事前登録は [DEBATE_E190_D.md §3](../E189-frozen-audit-20261231/DEBATE_E190_D.md) の 35479a177027135ba73aa1cbaa859937050e8b7e。Codex作業セッションからCPU版Pythonで実行。新規学習、永続更新、BP/STE、val/testの評価、GPU使用なし。

## 結果

**次診断候補は順位付けRのみ。** E189のSTOPを維持。Rは方向内一様選択との比較であり、R0に対する訓練改善を示す数値ではない。

|主効果|seed0 pp|seed1 pp|seed2 pp|平均pp|平均CE差|次診断候補|
|---|---:|---:|---:|---:|---:|---|
|G 生成平均 Z−F|−0.004387|+0.001717|+0.001907|−0.000254|−0.00038564|対象外|
|R B首位−一様|+0.015354|+0.012302|+0.010109|+0.012589|−0.00028952|該当|
|H C採否−同数ランダム|−0.003278|+0.012231|+0.000894|+0.003282|−0.00018510|対象外|

3効果とも各seedで32/32、8/8層。全96件で4対。F/Zの候補平均は対stay +0.005086 / +0.004832pp、B首位の順位利得は+0.015767 / +0.009410pp。C256採択率はF 53/96、Z 51/96、合わせて54.17%。全採択・全棄却プールは0/6。Hlayer +0.004737pp、Hlocal +0.001057pp。C1024のHは+0.004363pp、3/4条件のHは−0.000397pp。標本増量の費用に見合うか、分散が原因かは未確定。

C256採否後のF/Z平均は対stay +0.011953pp、CE差−0.00018318。参考R0は91/96採択、対stay +0.010427pp、CE差+0.00030137。実現差は対R0 +0.001526pp、CE差−0.00048456。計算量も候補集合も異なる。副のRは31N +0.017548pp、旧親 −0.004578pp。29Nは各seed出力層1件のみで、親内採択識別について情報がない。

再構成と本実験のCPU合計313.457秒（0.08707 core-hours、上限2）。計時12件のD平均1.08625秒、全体見積もり328.05秒で縮小なし。ABC 11,280回、D 31,056回の256件通常forward、1024件proxy suffix 336回。別途再構成照合18回。R0参照実行8.242 CPU秒、候補B/Cの共有評価52.869秒、D 167.841秒。C1024はC256と比べC単独で4倍の例数、全件共有評価で追加5,760 forward。3/4条件はC256を再利用。本実験プロセス最大RSS 437,848 KiB。データ取得・導入・テスト・再集計は実験時間外。

旧条件はRMSモーメント、複数辺のnested候補、独立選定とguard、終盤8192件、固定3600秒。今回のE188候補はA上の局所proxyと単一辺。旧版A8のスカラー除算と通常FP32演算に対し今回は全親でテンソル除算・演算順固定CPU forwardを適用した。旧親の結果から旧GPU軌跡の再現や各差異の単独効果は主張できない。比較する場合は親を固定し、数値条件と予算を揃えて、提案生成、履歴、同時変更幅と採否を分離する必要がある。

## 設計と照合

- E189のaudit.py、legacy.py、inputs.sh、build.shを再利用。E188は採否反映直後704k試行で再構成し、初期・best・lastのdigest、コード、固定scale、拒否履歴、モード、version、通常forwardを照合。成熟は40/107/110N。副は29N、31N、E132/133 moment_control 3600秒終端。旧親はZIPとログから初期・終端重み、固定scale、ステップ数、データRNG終端状態を検証。10Nは評価対象外。
- 主96、副72。stage番号0/1/2/3は成熟/29N/31N/旧親。NumPy default_rng([190,stage,seed,16,0,0])で入力・出力に続く隠れ3帯から各2層を無復元抽出。IDは[190,stage,seed,layer,rep,1]を使用。元poolはE188関数に合わせ[188,19000000+100000×stage+10000×seed+100×layer+rep,2,0]。同一ブロック内でtrain50kからA256、B256、C1024、D4096を無復元抽出。C先頭256を64ずつ4分割。過去train露出あり。別ブロック間の重複は許容。
- 全親の次試行モードとpool順序、IDと画像hash、重みdigestをdesign.jsonに保存。親の元ログまたはlast.ptのSHA256はsources.json、E188保存点のhashはproof*.json。旧親は全合法。Aのflip proxy降順・同点候補ID昇順で最大4座標。同座標のZ（0化）とF（符号反転）を元の親から各々測定。Uは0→非0の各辺で高score側を採り同数揃う場合のみ。R0は同じAとpoolでE188の現行候補順、正解純増、margin、採否、変更先を独立再照合。参照用の使い捨てコピー以外の変更は毎回復元。物理辺一意性と合法性を検証。
- 全候補のB/C判定をdecisions.jsonに保存し、Dに進んだ。BのCE最小、同点ID昇順。C256厳密CE改善が主、C1024改善とC256改善かつ4区画中3以上改善が副。通常forwardは256件固定、CEはFP64集計。D評価後にもdesignとdecisionsのhashを照合。計時対象は成熟各親の初回反復、層順0/2/4/6番の計12件。D結果は全件終了まで集計せず、既消費CPU秒と12件のD時間で予算判定。2 core-hours超なら副72を先に除外、次に成熟反復4→2、なお超なら中止。
- Gは各対のZ−Fの平均。Rは同方向のB首位−一様選択期待値。Hは同親同方向の有効首位N件から採択数kを揃えた無作為割当との差で、各首位の対stay値を採択フラグ−k/Nで重み付け。k=0,Nも含める。PPとCEで同じ式を使用。R/HはF,Z等重み。各層内の有効ブロック平均→層平均→seed平均。Gはn≥1、R/HとG2はn≥2。可用性は各seedで予定の80%以上かつ全8層。母集団はAで選んだ座標に限定。3本を個別評価し、平均≥0.01pp、全seed正、対応平均CE≤0、可用性合格のときだけ次診断候補とした。多重比較があり、層や反復は独立seedではない。

## 出力の読み方

- frozen.tar.gz はdesign、decisions、sources、proof*、legacy*。outcomes.tar.gz はsealed.json（D生値）。配列添字iは両者共通。ABCとmetricsのキーはpool辺ID。drawの2番目の配列に層・受け手・送り手・遷移先を保存。Dはd=wc−cw、pp=100d/4096、ce=候補CE−stay CE。gはmargin差。棄却時の実現差は0。
- summary.csv、seeds.csv、effects.csvは段階、seed、ブロック別。meanは候補一様平均、bestBは首位、realは採否後の対stay、vsR0は採否後の対R0。末尾F/Z/Uは方向、ZminusFは交互作用。Hlocalはブロック内全候補で採択数を合わせた差、Hlayerは親×層で合わせた差。H1024とHvoteは各ゲート固有の採択数。感度分析や副状態は主判定に含めない。
- acceptance.csv、rates.csvは方向別採択数と採択率、無情報プール割合。availability.csvは有効数と層数。candidates.csv、signs.csvは候補全件の救済・喪失、D上のCE差と正解差が同符号の不一致、同点。blocks.csvは供給量、モード、計算量。Uは候補数不足で旧親3件を除外。29NはOpenの21件がn=0。残る3件のみの副集計は全層を代表しない。

## 再現手順

Python 3.12、NumPy 2.3.5、torch 2.16.0+cpu、g++。E188-69089235-FINAL.tar.gz（SHA256 75ed6af5a4bc3e5635da815f6ea11b17900b332c3ea98e83d1605856009040dd）展開先をROOTに設定。初回はtorch導入が未完了でimport時に停止し、導入後に再実行した。実験値の取得前のエラー。

```bash
sha256sum -c SHA256SUMS
export ROOT=/workspace/shared/e188-final-69089235/verified
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
bash inputs.sh
bash build.sh "$ROOT"
python prepare190.py
python run190.py
python test190.py
python aggregate.py
python verify190.py
```

再集計のみなら配布フォルダで両tar.gzを展開し、末尾2コマンドを実行。配布ファイルの検証は再実行前に行う。処理時間とRSSは環境依存。

