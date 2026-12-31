# E189 固定親の単一提案監査

mssfj / tdt dev ・ [事前登録 §3](../E188-convergence-20261231/DEBATE_E189.md)（実験定義は 178b41d317b48e0c1e0438893680b7a2379f40b5）。Codex作業セッションからシェルでPythonを直接実行。CPU専用、GPU・val/test評価・恒久更新・後続実験なし。

## 判定

**STOP**。成熟3親（seed 0/1/2、40/107/110N）各8層で全16方式を評価。全条件を満たす方式は0件。欠測親0、全120ブロックでR0照合成功。以下は棄却を0とする提案当たり平均。ppは100×(WC−CW)/4096、CEは候補からstayを引いた差。

|arm|対stay pp|対R0 pp|対stay CE|採択率|対R0 seed 0 / 1 / 2 pp|
|---|---:|---:|---:|---:|---|
|0000|+0.008138|0|+0.00031542|91.67%|0 / 0 / 0|
|0100|+0.024414|+0.016276|+0.00025230|75.00%|−0.006104 / +0.042725 / +0.012207|
|0001|+0.017293|+0.009155|−0.00007328|41.67%|−0.042725 / +0.061035 / +0.009155|

対R0最大の0100は対stay CEが正。独立採否0001は平均差+0.01ppと各seed下限−0.01ppを満たさない。0100の対stay ppは10N +0.044759、29N −0.006104、31N −0.012207、旧親 −0.011190。31NではR0よりCEが+0.00008759悪化。旧親も31Nも一次判定には含めない。独立単位は3 seed。過去に学習したtrainに対する局所的な比較で、汎化や収束の主張はしない。

## 手順と検証

- plan.json に順番と元IDを保存。NumPy default_rng([189,seed,k]) で隠れ層1–5、6–9、10–14から各2層、入出力各1層。先頭4層は入出力の一方と隠れ各帯1層。A/B/Cは順に256件ずつ、続く4096件がD。Dのラベルや出力は選定・採否に渡さない。元画像・ラベルのSHA256はE188 core.RAWと照合。blocks.csv に各標本集合の画像＋ラベルhashと過去露出。exposureは各IDの累積学習抽出回数（旧親では提案・選定・guard用に抽出された合計、実際にguardが不要だった場合を含む）。E188の付加診断へのD露出は別集計。
- E188は704k試行反映直後。層順・モード・拒否履歴・old・コード・scale・version・digestを照合。initial/best/last保存値と再構成値からの通常forwardを同じtrain先頭256件で完全一致確認。履歴undoは同じ辺を直前の状態に戻した回数。新しい試行には次試行のunlockを適用。
- E132 seed0、E133 seed1/2 は3600秒 moment_control last.pt。各ZIP内の初期値と固定scale、全採択ログからのコード再構成、step数、学習データ乱数の終端状態を照合。99,954三値・16線形・7残差・ReLU・gain 0.5・分割5900。旧版A8は最大値/スカラー127、通常のFP32積和とmeanによるRMS。全親の今回の測定は修正版E188のテンソル除算・演算順固定の積和・二分木RMS。旧親は全合法モードで診断し、旧GPU学習軌跡の数値再現とは扱わない。
- 元のcore.trialを使い捨てコピーで実行しAの候補logitsを再利用。独立に同一pool・順位を再生成し、d/g・勝者・変更先を照合。検証上Aのbaseとproxyは2回（計数に含む）。通常forwardは常に256件、margin差とCEの集計はFP64。ID順で同点解消。armは左からCE選定、B選定、CE採否、C採否。主Dは採否前和集合287候補に限定。全棄却の実現利得は0。
- 最初の12ブロックは各E188親の先頭層。平均0.621707 CPU秒。追加1ブロックを主監査55件相当として保守的に予算計算。親取得の都合で旧親の実行は別プロセス。抽出は取得前に固定した同一plan。両系列で主監査8層と追加4層を実施。29N同一乱数の全合法比較は既に全合法3/24、変更21/24。29Nの17件は物理辺67–119本、残りは128本。補充や置換なし。Top4欠測なし。
- 追加監査の選択はBのCE、採否はCのCE。幅4同士と幅8同士を分けて比較。zeroは先頭3辺と重複しない最良のゼロ化、なければTop4。nestedは1/2/4/8辺同時。incrementalは共有キャッシュ利用時の追加B/C評価CPU秒。D先頭1024のoracleは元プール全方向＋プール外32辺の合法方向。受け手内外と旧コードで層化し無作為抽出。Open時はゼロからの遷移に限定。候補不足や符号層なしを0件の改善と混同しない。

## ファイル

- main.tar.gz は plan, main, old, alt, proof*, legacy*, pilot のJSON。heavy.tar.gz は audit* と oldheavy* のJSON。各レコードのnameはseed-k-抽出順（3600は旧親）、edgesは層・受け手・送り手・遷移先。Dキーは候補ID、301/302/304/308はnested。各候補d, wc, cw, g, ceはstay差または救済・喪失件数。
- arms.csv、seeds.csvは段階別とseed別。varは層間の標本分散。miss/harmは改善棄却/悪化採択を全提案で割った値。effects.csvとcontrast.csvは非対象因子を平均した各主効果と交互作用（maskの1が対象、高次は差の差）。legal.csvは29N対照。pools.csvとpooled.csvは追加診断。oracle.csvとavailability.csvはD1024上の正解純増件数、存在率、Top4 CE選定・採否の実現値からの差。部分集合に候補のあるブロックだけ集計。有限標本内の最大値で全空間の枯渇は判定できない。
- result.json は実験両プロセスのCPU秒合計とブロック内forward数（別途初期・best・last照合18 forward）。cost.jsonとoldcost.jsonは各プロセスの最大RSS KiB。予備のseed0再生14.288 CPU秒、追加露出集計14.206 CPU秒は別計上。テスト・入出力・セットアップを実験時間に含めない。

## 再現

Python 3.12.16、NumPy 2.3.5、torch 2.16.0+cpu、g++。作業ディレクトリは本フォルダ。E188-69089235-FINAL.tar.gz（SHA256 75ed6af5a4bc3e5635da815f6ea11b17900b332c3ea98e83d1605856009040dd）展開先をROOTとする。既定 /workspace/shared/e188-final-69089235/verified 。使用したE188の6ソースはdevとgit blob単位で一致。build.shは不要な学習用importとCUDAバインドを除外しordered.cuのCPU関数だけをコンパイル。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export ROOT=/workspace/shared/e188-final-69089235/verified
bash inputs.sh
bash build.sh "$ROOT"
python audit.py >log 2>&1
python legacy.py >oldlog 2>&1
python exposure.py >exposure.log
python tests.py >tests.log 2>&1
python report.py
```

再集計だけなら両tar.gzを展開して python report.py を実行。タイミングとメモリは環境依存。元チェックポイントは変更しない。


## 追加監査と費用

29Nで全合法化したR0の現行比は全24件 −0.003052pp、変更21件 −0.003488pp。成熟親12件のB/C CE固定では、Top4 −0.024414pp、順位5–8追加 −0.020345pp、逆方向追加 −0.028483pp、zero +0.016276pp、nested −0.008138pp。主監査の採択規則をこの結果で変えない。D先頭1024で正解純増が正の候補はTop4で9/12件、プール内全方向とプール外で各12/12件に存在。プール内外合計の候補最大は平均+3.25件、Top4 CE方式の実現値は−0.25件。oracleはDを使った事後診断のみ。

実験CPU 785.857秒（0.218294 core-hours、上限8）。別計上の予備再生・露出集計を含め814.351秒。各プロセスの最大RSSは446572 / 524912 KiB。ブロック内の通常forward 91918回、proxy suffix 402回。検証は python verify.py で両tar展開後の一致、合法方向、追加監査のB/C、成熟親の整数基準を再確認できる。SHA256SUMS は配布物の検証用。
