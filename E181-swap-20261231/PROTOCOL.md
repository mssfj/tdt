# E181 preregistration
Base ae4f6af4bd97d4fe0e4df3c5f567d3f2d2bc9a34. Section 5 of [discussion](../E180-steps-20261231/DEBATE_E181.md).

 E181 実施用の統合事前計画

### 目的・固定条件
新規初期seed181005〜181016の12親、E180のBClip境界64、8受け手、128ゼロ物理辺×両符号256合法遷移、16物理辺提出、純正解増→平均margin→ID、完全同点無更新。層1→7→13巡回、隣接ゼロ開通のみ。CPU一スレッド、600秒総計上、GPU/BP/STE/公式val/testなし。

### データ
先に12親各層化B1024と、各親/各分岐時点(0, 24, 48 attempt)のX256/Y256を予約し、全親・全方式の更新列からB・診断画像の元IDと同一生画像を全除外。Bと診断画像間、診断X/Y間は非重複。可能な限り診断セット間も非重複で事前固定し、もし再利用を要する場合は事前に記録、同一分岐内のX/YとBとの非重複は必須。過去監査/選定との重複率を報告。親別訓練を固定乱数順で非復元走行、使い切った場合は事前固定次順。同じ親の各方式間で画像順共有。画像数は固有ID数と役割別延べ使用数（選定/採択、同一画像再使用も両方報告）を区別。診断と監査は全訓練列や選定判断に使わない。

### 3方式
- Same256: X→X, Y→Y。
- Cross-Fresh: X→Y, Z→W。
- Swap: X→Y, Y→X（2試行でSameと同じ512固有画像、既適応重み再利用のため因果分離と称さない）。偶奇別採否・純正解増/マージンをログ。各方式・各試行で共有乱数、現在の合法集合から候補抽出。8受け手内不足はE180同様無更新ログ、候補増補なし。採択純正解増>=1 vs 0・marginのみ、拒否、密度、合法候補残数、時間を記録。

### 時間・スナップショット
3方式×12親×10秒=360秒実時間（準備/暖機別状態で復元、実行順固定乱数による回転、候補/選定/実採択/更新を計時、deadline前に完了した更新のみ）。最低Same/Swap96試行、Cross48試行、時間不足時は追加し固定時刻に算入しない。共通24/48試行、等標本Same96/Swap96対Cross48（延べのうち異なる標本割当24,576枚; 実固有画像が巡回により異なる場合は明記）、0/4/10秒。3要素の計時ログ・全状態ハッシュ・更新を保存。600秒枠：探索360、追加目安80、分岐40、監査/準備120。独立の事前ベンチで必要数完遂の見込みが立たなければHOLD。結果を見て親数/方式/時間を変更しない。

### 共通親分岐
Sameの0,24,48試行後の保存済み重みと、更新・Bと独立した同一X/Yを用い、同じ親・同じ層（次の巡回層）・同じ合法候補プール/乱数からXX,XY,YX,YYの仮採択を独立に1回ずつ計算。各方向の選定候補・採択差・重み状態を別に記録。前の仮遷移を次に持ち込まない、復元テスト。各分岐後のB純正解増/CE/marginを凍結後に通常forwardで監査。方向平均（XY+YX-XX-YY）/2を時期/親別に集計。比較は役割バッチ数同一、同一試行内の異なる固有画像数は異なるため、固有標本効果を完全識別しない。全軌跡・仮採択・B番号・監査前状態ハッシュをSHA凍結commit後にB初評価。

### ゲート（事前固定の工学判定）
G1 主：Cross 10秒のB純増合計>0、Sameより厳密に大、12親中8親以上でSame以上、最大正差を持つ一親を除外した合計差>0。各条件を独立報告。未達ならCross標準採用STOP。
G2 継続進行：Crossの4→10秒合計純増>0、8/12親以上で後退なし。同じ条件をSameに独立適用。短期のみで長期/飽和を断定しない。
G3 診断：同48試行Cross vs Same、等標本Same96/Swap96 vs Cross48、Swap48/96 vs Same48/96、共通親分岐の時期/親別方向平均・合計・勝同敗・最大寄与除外を別に報告。主ゲートを救済しない。追加候補・監査の欠測や不整合はHOLD。候補追加・Strictは未介入、診断ログで次回設計を検討。



## Implementation details
E180 unique train split, seed 1810000. Reserve B first then 36 disjoint stratified X/Y pairs, leaving 19280 train IDs. SeedSequence [181,j,cycle] shuffles. Shared proposal seeds 18100000+10000*j+i, diagnostic offset +1000000. Zero-based parent and attempt indices. Swap uses X,Y then Y,X. Same uses X then Y. Cross consumes two new blocks each attempt. Rotate seeded order per parent. Include the first overshoot in raw logs only for attempt comparisons. Record preparation and pool generation, proposal and acceptance/update durations. For an insufficient training pool skip the update. Incomplete diagnostic pool gives HOLD.

Independent warmup then one three-layer benchmark per method on seed5000 using only update images. HOLD if elapsed + sum over methods of 12 × (max(10, minimum attempts × mean seconds) + one attempt) + 90 seconds for forks, logs and audit exceeds 600. Account bench, train including forks, and audit process wall times. Exclude synthetic tests, offline reporting and transfer. No retry on results. For largest positive removal take one largest parent gain (zero adjustment if none). All three forks use layer 1. B is scored only after trajectory commit.
