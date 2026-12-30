# E178 single-transition transfer
Base c8e88dd042c1529e88d9235aca87fed3e6921c5f. Section 5 of [the debate](../E177-clip-20261230/DEBATE_E178.md) governs unchanged.

 E178 司会統合案（実験開始前）

**目的**：E177の候補集合と時計のGOが未使用初期親でも再現し、Bを参照できない実用採択1辺でも正解増分が残ることを確認する。

1. 新規初期seed178005〜178020（過去seed・親digest照合、重複があれば評価前に新規seedの固定リストを明示）×層1,7,13＝48単位。親ごとにtrainより層化P256、採択C256、監査B1024を元ID・生画像非重複で確保。3層内共有、16親間非復元の24,576例、過去使用との重複率集計。公式val/testは温存。不足はHOLD。
2. E177と同一合法母集団（ゼロ辺128、両符号256遷移、8受け手）、P中央値δ、16異なる物理辺。BClip主方式を一切再調整しない。BRaw、R64-Clip（同τ）、Cross、FairS、一様1000回を同じ母集団で比較する。全選択提出をSHAコミットで凍結。
3. P/C各256例で全256候補の実重み変更通常forwardを実測し、各方式が提出した16辺から「純正解増分の最大→平均マージン増分の最大→固定ID順」で1辺を仮採択。無更新（正解増分0、マージン増分0）も候補として含め、完全同点は無更新優先。主判定は同一Pで採択、独立C採択は同じ規則で対応診断。一様1000抽出も同じテーブルで採択。Bはここまで読まず、全採択辺とB例IDを再凍結後Bを全候補実測する。更新は独立の単発シミュレーション（方式ごとに同じ親へ戻し、反復更新しない）。
4. 評価：B集合取り逃し、採択1辺の実B純正解増分（無更新0）、提出中B最高と採択との差、P/C採択一致、P/C採択での拒否・救済・悪化率、CE差、親/層別、過去重複率。主選定時計（親・16suffix・ランキング込み）と実運用の16候補通常forward採択・前処理込み時計を別計測、診断全256候補は時計に混ぜない。同一条件/ウォームアップ/複数反復。PとCの追加親計算等の費用も含める。Direct16は固定辺評価参照で探索全体コストとは異なる。
5. **G1 集合**：初期B取り逃しが一様比15%以上減、FairS・Cross以下、16親中11親以上一様以下、親込み選定時計FairS比10倍以上、direct16未満。旧条件（FairS15%以上減・全親非劣性）は別記。
6. **G2 実用1辺**：P採択B純正解増分合計>0、一様期待値を厳密に上回りFairS以上、P採択込み実時間FairS採択込み未満。同一規則のC採択でも同条件を診断し、P失敗をC成功で救済しない。G1/G2双方PASSで新規初期親の条件付き有望判定のみ。全方式無更新など識別不能はHOLD、その他未達はSTOP。新規中後期親、36step反復や訓練曲線はこの段階の成果と称さない。
7. CPU600秒（選定/公平時計160秒、P/C全候補各60秒、B200秒、余裕120秒、概算）。不足時はB参照前に計画に沿ってHOLD、主単位の後付け選別禁止。プロトコル、提出と採択のSHA凍結、完全な結果・根拠・再現手順をGitHub保存。GPU・BP・STE・公式val/testは使わない。



## Implementation details fixed before observations
Order seed then layer. Train split as E176. default_rng(1780000) permutation, keep first per distinct raw image. Allocate 25/25/102 per class plus rotating extras from parent index + 0/6/2 respectively, shuffle within each batch. Record previous overlap against archived IDs and raw bytes. Only ID, label and duplicate checks on B before audit. Pool seed 1781000+10j, R64 seed 1782000+j, Uniform default_rng(1783000+j) as E176, j zero based. Commit submission with all indices, then lock B indices again with acceptance. E177 proxy and E176 Cross unchanged. Direct ordinary margin in float64 after FP32 margin subtraction. Signed CE gain = parent CE minus chosen CE. Report net-positive and negative unit frequencies, rescued and harmed examples, rejection, signed gap to highest submitted B count (can be negative on rejection). Rejection ID 256.
 
Single-thread CPU. After submission, separately benchmark primary/FairS/direct with one warmup plus three rotating repetitions. Selection includes fresh parent, probes, ranking as E177. Operational times add raw batch tensor preparation and pool generation, then ordinary evaluation and decision over submitted 16. Reuse the timed selection prefix for both paths, including the P logits for P decisions. C includes C preprocessing and a separate parent. Alternate P/C evaluation order. Direct reference uses parent plus first 16 even IDs with margin calculations. Mean over units of within-unit median seconds. Diagnostic full P/C/B tables excluded from strategy timings. Missing/incomplete, Uniform total regret zero, integrity error, or uninformative all-reject comparison yields HOLD. Report C separately. No restarts. 600 seconds wall across submit, accept and audit including imports, excluding synthetic tests, inventory check, file transfer and offline verification/reporting. 1000 draws are finite estimates. No automatic follow-up.
