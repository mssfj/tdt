# E179 prospective registration

Base e99e5c2ae319d36a89ffc9ca5457359896be846f. [Moderator section 5](../E178-accept-20261230/DEBATE_E179.md) adopted verbatim.

 E179統合計画（開始前）

1. 新規初期seed179005〜179020（既存親digest照合、必要な代替seedは結果前に固定）、各層1/7/13の48単位。trainからE178と同じ層化規則でX256、Y256、B1024を16親（3層内共有）ごとに元ID・生画像の非重複で抽出。過去データ重複率記録。公式val/testは温存。親間非復元不足はHOLD。
2. 同じ256合法遷移（128ゼロ辺の両符号、8受け手）、同一候補母集団でX/Y各々からE177凍結BClipの16異なる物理辺選抜。各標本のδ（合法辺非零絶対変位中央値）、境界64、τを規則通り算出。BRaw、Cross、FairSも両方向を対照。一様1000抽出はX/Yで同じ16辺セットを使い、厳密組合せ期待値も計算する。全提出（Pool512を含む）を凍結。
3. X/Yそれぞれ全256候補通常forward実測を共有。X選抜16辺にX採択=XX、Y採択=XY、Y選抜16辺にはYX、YY。採択はE178通り正解純増→平均margin改善→固定ID、無更新(0,0)を完全同点優先。交差主方式=(XY+YX)/2、同一=(XX+YY)/2。実際の1回の候補評価と採択は片方向だけを使う。各方式の一様交差・同一差は同一提出なら厳密0であることを検証。
4. 追加データ量対照：Pool512-B64はX+Yの同じ512画像からδ・|m|最小64・τを算出、予測は新たな固定方式で16物理辺を提出。親を256ずつ処理、採択は同じX/Y実測表連結の512例で正解増分合計・平均marginにより判定。補助Pool512-B128は境界率25%固定。基準表を再利用しても、形状差・費用を隠さず独立時計を測る。Split256は今回対象外。
5. 全採択辺およびBのIDをB監査前にSHAコミット、以後B全候補通常forwardの共通表を使う。B純正解増分、取り逃し、救済・悪化、無更新率、CE減少、全方向の親・層差を集計。一様のMC平均/有限乱数誤差と厳密期待値を記録。親込み候補選定と片方向の採択込み実測時間を比較（時計は各方向中央値の平均、8親×3層固定、同じCPUスレッド、ウォームアップ、繰返し）。診断全候補の計時とは分ける。Pool512-B64の実測時間も別記。
6. **G1（候補・速度）** E178の集合ゲートをX/Y平均で継承：一様比15%以上減、FairS/Cross以下、11/16親以上一様以下、選定FairS比10倍以上、固定16辺直接通常forward時間未満。旧全親/FairS比15%減も報告。
7. **G2（交差主判定）** 交差BClipのB純増合計>0、同一BClipと交差一様を厳密に上回り交差FairS以上、16親中11親以上で交差≥同一、採択込み片方向平均時計がFairS未満。全親差・勝/同/敗も区別して報告。方向ごとに評価し、Bで良い方を選択しない。
8. **G3（同じ固有データ予算の方式比較）** 交差平均>Pool512-B64を別ゲートとして記録。G1/G2通過でもG3未達なら実用上の分離優位は未確認で、多段更新前に費用効率の検討が必要。補助B128は判定には使わない。
9. CPU600秒、Astra概算X/Y実測100秒、B180秒、双方向選定・時計250秒、余裕70秒。準備段階で時間見積りが厳しければ補助Pool512-B128をB前に除くことを事前コミットで固定。欠測・主判定不完了・品質識別不能はHOLD、その他はSTOP。実コード・プロトコル・凍結SHA・結果・生データ・再現手順を別フォルダへ保存。GPU、BP、STE、公式val/test、連続多stepは使わない。



## Fixed implementation details
All 48 units including auxiliary B128. E178 seed order with 178 replaced by 179 for split, initial seeds, pool and uniform. X/Y take the roles of P/C in that split. Transitions and Uniform draws shared. No substitution. Select by original image ID for absolute margin ties. Combine two parent traces (X then Y) before Pool boundary selection. Each pooled probe has batch size 64 or 128. For pooled acceptance sum the two net changes and average the two FP64 mean margin changes. Each ordinary evaluation uses batch 256. No claims of numerical identity to single 512 execution.

One CPU thread. First 8 parents × 3 layers in both directions, one warmup plus two timed repeats with rotated method order. Mean of unit-direction medians. Use E178 clocks for primary, FairS and direct. Separate Pool clocks per unit and size with same repetitions, selection from two parent traces and operating cost with both raw batches, pool generation, two sets of 16 real forwards and decision. Diagnostic tables excluded. Estimate 600 s ceiling with 180 s B, 100 s X/Y, 210 s timing, 70 s submission and 40 s reserve. Count command wall times including imports. Synthetic tests, offline verification, reporting, transfer excluded. Preserve three commits before B audit. No timed restarts.

Use fixed 1000-draw means for gates and exact expectation as check. No-update ID 256. Zero Uniform regret denominator, all uninformative rejections, integrity error, missing required results or timeout imply HOLD. G3 is separate. Neither cross average nor symmetric reuse of data establishes a pure causal effect.
