# E183 preregistration
Base 7d7bf8ca163fab081ee65aefe0d5390d2178d58b / E182-edit-20261231/DEBATE_E183.md

## 5. E183 実験用統合事前計画
### 固定条件
新規初期seed183005〜183016の12親、過去親digest照合。Same256-BClip境界64、層1/7/13巡回、8受け手、現存128ゼロ物理辺×両符号256合法有向候補、16物理辺提出（E182 Open）、通常P256で各候補を実測。直接反転・削除なし。各方式共通の受け手・候補抽出乱数を独立分岐後の現存合法集合に適用。不足はE181/E182 Openと同じ不成立・無更新記録。候補再提出や追加探索で救済禁止。BP/STE/公式val/test/GPUなし、CPU1スレッド。

各候補のP上の正解純増をd=救済−喪失、更新直前基準の正解喪失数h、平均分類margin改善gと定義。適合候補をd降順→g降順→ID昇順で1辺採択。基準：
- Base：d>0 または (d=0 かつ g>0)、E182と同じ。
- Strict（主）：d>0のみ。
- SafeMargin（副）：d>0 または (d=0 かつ h=0 かつ g>0)。d=0,h=0なら救済も0。Baseの上位1辺が不適合でも既提出16の中の適合候補を選べる。該当なしは無更新。gの閾値追加なし。d>0時はh>0も許容するため既正解保持保証ではない。

### データ・時間
各親に層化B1024（計12,288枚）を元ID/生画像非重複で先に確保、全B画像を全親・全方式の更新列から除外。残余を固定乱数順で非復元、尽きれば次の固定順。画像列共通、過去監査/選定重複率、割当・固有・役割別延べ数、巡回回数を記録。過去全履歴からの完全未使用Bは現在のtrainでは確保困難、公式val/test温存。

12親×3方式×10秒=360秒、CPU1スレッド、実行順乱数で回転。ウォームアップ別状態から復元、前処理/候補/順位/16実測/必須記録/採択/更新含む。期限までに完了した更新のみ10秒断面。各方式最低96attemptに不足なら追加（固定時間の成績と分ける）。各試行16候補のd,h,救済,gと3規則の仮採択IDを固定長の軽量メモリ記録、実更新は割当方式だけ。集計・圧縮・ファイル書込みは10秒計測外かつ600秒総計上内。状態ハッシュ・時刻・全採否・不足・負荷ログ。仮採択は同一現在状態の局所比較に限る。

全軌跡とB番号・診断対象をSHA凍結後、通常forwardでBを初評価。0,4,10秒、48,96attempt、各親の3方式の10秒内最小採択数に揃えた断面（0なら診断不能として記録）、消費時間・標本数も記録。最初の規則間分岐が同一状態・同一候補・同一標本に基づくことを実測ハッシュで確認し、共通状態で選択された候補と無更新を各々独立に再構成してB差を評価。初回が存在しない場合はなし。以降の軌跡上の仮採択は状態差を含むため反実仮想の累積結果と称さない。事前ベンチで最低96・必要監査を含め600秒超過見込みはHOLD、途中条件変更禁止。残り240秒は準備/追加/監査/検算。

### ゲート
G0 全36本・各96試行、合法性/状態再生/データ隔離/凍結/600秒に合致。未達HOLD。
G1 Strict主：10秒B純増合計>0、Base比**合計+36以上**（12,288枚に対して約0.293ポイント）、8/12親以上で非劣、勝>敗、最大正寄与親を外しても差>0。未達Strict精度優位STOP。
G2 SafeMarginにG1同条件を独立適用。Strict直接比較も報告。G1を救済しない。
G3 構造効率の独立副判定：各変更方式のBase比10秒純増差合計−12件以上、非ゼロ純増30%以上減、終端初期正解喪失が厳密に減少、3条件同時。合計−12は親平均1件の工学許容幅で統計的非劣性でない。G1/G2を救済しない。25%削減も数値報告のみ。救済、終端初期正解喪失、観測再悪化、CE、margin、4→10秒、更新率/拒否、純増0で正誤入替あり/なし、非ゼロ100本増加当たり純増（増分0なら未定義）、等step/等採択更新数を診断。短期修正可能性のみ、長期収束/推論高速化は未実証。

実験専用branch・専用フォルダ、事前プロトコル/コード/テスト/すべての必要生ログ/凍結SHA/結果/再現手順を保存。E183は計画段階。


## Implementation lock
E182 Open drawing and proxy, replacing RNG prefix 182 with 183. Equal update cut is earliest completion of the minimum number accepted by 10s per parent (undefined if zero). First joint disagreement across the three actual trajectories through their common logged length, at identical before digest, IDs, images, candidates and measured scores. Replay distinct chosen actions independently including no-op. Reharm measured at shared scheduled cuts (excluding matched-update and fork). 16-value vectors logged in memory and compressed outside the timed run. Independent warmup on seed 5000 for three attempts per method then three timed per method. Project elapsed including tests + 12 times sum over methods of max(10s,96 times mean attempt seconds) plus one step per run plus 95s overhead. HOLD if above 600s. Budget includes tests, benchmark, training, verification, audit, aggregation. Documentation, network transfer and waiting for GitHub excluded. No reruns based on scores.
