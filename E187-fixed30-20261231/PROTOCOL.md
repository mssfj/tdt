# E187 Fixed30
Base b9aeac19ec9f327df28993ba7f2120cb2a3179e9 / [確定議事録](../E186-rank-width-20261231/DEBATE_E187.md)

（Fixed30）
- 新規seed187005〜187012、8親×T4/T8初期から各30秒、同一親状態から独立、奇数T4→T8偶数T8→T4。CPU単スレッド、GPUなし、E186 T4/T8完全互換。Same256、Open128ゼロ物理辺×両符号（同点はstable入力順／負符号先、代表符号・物理辺一意）、8受け手、16suffix BClip、選択層1/7/13、Base採択、BP/STEなし。データ列・候補生成同親同期、用途別独立、状態差後は合法候補同一を要求しない。T4は同ランキング先頭4、T8先頭8。候補不足時はE186 short記録、K不成立でG0保留。決定論・E186互換・prefixを事前専用テスト。
- 壁時計固定、開始前RNG/母集団/B IDハッシュ事前登録。時計に候補選出・前処理・実測・採択/更新を含め、時刻まで完了した最末状態。締切後試行をログし断面除外、延長禁止。必須時刻0/8/16/22/30秒（全16軌跡）。補助は試行144/288/432（reject含む）、受理128/256/384（非ゼロ増と同一）、各親到達数/対応親数・欠測明記、到達親限定で採否不可、全8親両方式共通の最大断面で等進行度区間診断のみ。B到達+50〜250（50刻み）は上記固定時刻/試行/受理断面の評価済みスナップショットだけから最初に超えた断面の到達時刻の上限を参考記録、追加全試行B評価はしない。未到達・非単調・粗さを明記。断面を事後変更しない。
- CPU480s学習＋120sすべての他費用（事前テスト/ベンチ/準備/保存/凍結/検算/監査/集計含め600秒硬上限、事前の計測余裕を含め、超過見込みなら本体保留）。実測壁とCPU双方記録。
- B1024/親×8、親間元ID・生画像非重複、T4/T8共通、今回全更新と選定/採択から完全隔離。全16本とログ/コードをB監査前にコミット凍結し後から一括B評価。E186のB値8149流用せず、過去監査・選定（E186も追加）元ID/生画像重複・履歴不明再計算し完全未知評価ではないと明記。公式testなし。
- 全時間断面、各比較可能な補助断面：B純増、親別差、区間B純増と受理/試行速度・K/実測辺/suffix/基底選抜費/通常実測費、非ゼロ増・B/100（限界増分も）、合法ゼロ辺残・受け手別候補数/不足補填・重複、受け手集中、P正/margin-only/reject、CE/margin、救済・喪失・re-harm、割当/固有画像/巡回を記録。後半生増分は進行度差あり、等試行/受理で補助比較（厳密な因果分離ではない）。
- G0 必須全16本完走/時刻断面、総CPU≤600、K・合法性・候補不足0・テストと検算一致・隔離重複ゼロ・凍結確認、歴史重複計算、NaN/例外なし。補助未到達はG0不成立の理由にはしないが明示。G1累積実用優位=30秒T4−T8≧+40、6/8親以上厳密勝（tie除外）、当該比較の最大寄与1親除外正。D30>0も別記し微差を混同しない。G2 T4の22→30秒合計B増分正（絶対継続のみ）。6/8親非後退、後半T4−T8差、reject<15%は診断表示のみ・採用要件でない。G0/G1/G2 PASS=30秒までの暫定T4支持。G1 PASS G2 FAIL=累積時間優位は確認・継続は保留。G1 FAIL=採用拡張保留、T8復帰や切替の効果は未実測。G0 FAIL部分結果のみ。長期収束・汎化・GPU速度・枯渇原因は未検証。

E187実験実装をCodexで開始する。別枝のみ、事前登録/凍結後監査/結果・再現手順を保存しrootがdevへ非force反映確認。

## Operational lock
E186 RNG algorithm with prefix 187 (split 1870000, streams [187,j,cycle], draw 18700000+10000*j+i). Zero-based j,i. Odd seed T4 first. Count only completed attempts at deadline. G0 requires no shorts and complete time cuts; auxiliary unavailable cuts have no imputation and no partial-cohort adoption comparison. Progress intervals compare adjacent cuts common to all 16 runs from zero. Reharm counts each rescued image lost at any later observed cut once. Thresholds are first observed net gain >= target at a scheduled snapshot; use time of completed state, record subsequent fall below threshold and missing values.
Benchmark uses seed 5000 on non-B inputs. Warm 3 steps per policy then reset and time 6. Estimate setup and bench elapsed + 480 + 8 times sum of measured mean step durations + 85 s reserve (E186 training overhead ~16, replay ~22, audit ~12, report ~8, plus margin for larger trajectories). HOLD if projected over 600. Local testing, bench, training, writing logs, freeze manifests, verification, audit and aggregation are charged. Process CPU and elapsed time recorded. External GitHub transfer/wait and manual documentation excluded. Never rerun trajectories based on outcome. No direct dev change.
