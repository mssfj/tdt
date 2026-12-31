# E193 | mssfj

[初回校正69148507](results/calibration-69148507/README.md)はINCONCLUSIVE。前契約は[削除済み](results/calibration-69148507/OPERATIONS_CLOSE.md)。新規1台での再実行用に運用を更新。mssfjの指示で30/36時間と固定金額の上限を撤廃。起動・校正は2時間以内、[事前登録 §3](https://github.com/mssfj/tdt/blob/b191f421215525ed81a1cdc33876465b5292ceb3/E192/DEBATE_E193.md)の科学条件は維持。校正は同じ別seedで0からやり直す。[起動・監視・退避](OPS.md)参照。実機での再実行は未開始。

## 固定した実装

- 新規193001–193006、別校正193099。R0先行、残るRA/RB/Sをseed順に循環。1 GPU直列。E188 correctedの99,954変数・16層、初期分布・固定scale、乱数、K4物理辺一代表を継承。N=704試行=44層巡回。ゼロ数128未満または直近200で棄却61以上なら当該層を解禁、30N=21120で全解禁。SはR0の30N保存状態を使用。外生乱数はseedと試行位置で再構築。S費用は実測prefix込み。実行時間の合算では共有分を1回だけ数える。
- 初期化前にtrainの並びを5900で再現し、[193,0]でD4096/Q1024を順に無復元抽出。残り44880からE188 A系列を供給、各試行でAを除いた集合から[193,seed,i,3]でB256を無復元抽出。val/test不使用。R0はAの正解数差・平均margin差の降順、RAはA、RBはBの平均CE最小、同値は小ID。共通のA辞書式正のみ更新。
- 校正R0の0/15/60N各16試行でE188 trialと自実装をCPU/GPU各々照合。デバイス間はE188 fixtureのlogits許容差 atol=rtol=2e-5、候補・採否・順位・更新状態一致。各点256試行でRBとlazyを交互順に実行しB全候補CE、勝者A、履歴・状態等一致かつ合計純時間短縮のみ採用。不成立時は元RBを3点で再計時。切替復元の16試行照合を含む。
- Cは校正R0 120Nの同期済み試行秒の和。16試行完了点のうち閾値以下の最後を保存、超過検知用の未完サイクルは復元し別計上。主終端95–100%C必須。各N、30N、10/25/50/75/100%C、全枝到達最小整数Nを記録。fullは256例、suffixは1024例のバッチ呼出、suffix64は64例換算。reverseは同一座標への前回採択の逆操作。ログはSのみprefixをR0から参照。
- 全24枝の完走・ログ・ハッシュ確認後のみ評価。Qは各終端の次の1試行のTop4全候補を仮評価。元の枝は更新しない。report.jsonの主比較RA−R0、副比較RB/S−R0。6seed等重み、差は左−右、範囲は最小最大。各GOは平均≥0.50pp、5以上正、平均ΔCE<0。RA優先、RBの対RA、Sの対選出通期枝で≥0.20pp、5以上正、平均ΔCE≤0なら順に優先。単独GOはその枝。全NO GOなら系統探索終了。75→100%平均+0.20pp以上は収束未判定。複数比較であり5/6は有意性を保証しない。課金を含む最終検証前の結果は暫定、破損や未達時はINCONCLUSIVE。

## CPU再現

Python 3.12、NumPy 2.3.5、PyTorch 2.16.0+cpu、g++、GNU tar。devのE193を作業ディレクトリとし、隣のE188-corrected-69089235を参照。生成先は空の新規パスを使う。

```bash
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
bash build.sh cpu
bash inputs.sh
python3 test_engine.py -v
python3 ops/check_watchdog.py
python3 test_ops.py
python3 test_budget.py
python3 run.py smoke local-run
python3 verify.py local-run
tar xf finalproof.tar.xz
python3 verify.py finalproof
```

CPU試験は別seed 193199、校正48試行、各64試行、切替16試行、試行数ベースの疑似閾値。実験の比較値には使えない。test_budgetは人工時計で実際の費用分岐をテスト。初回の短縮試験でlazyの余分なforward回数一致要求を検出し除外した。時刻・秒数・lazyの速度判定は実行依存。実機への引継ぎは [OPS.md](OPS.md)。
