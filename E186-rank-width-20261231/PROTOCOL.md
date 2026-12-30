# E186 Rank and width
Base 4694f2f47b8f2aeb35c2126e41894be3e3203f1e / [確定議事録](../E185-carbon-r-20261231/DEBATE_E186.md)


- 最新dev基点、新規初期seed186005〜186012（過去digest非重複）、8親×T8/T4/S8 16秒。CPU単スレッド、BP/STEなし、既存Same256、選択層1/7/13、8受け手、Open128一意ゼロ物理辺×両符号、BClip 16suffix、Base採択。親内同初期/データ順/候補生成乱数、順序mod3巡回。BClipスコア計算・代表符号縮約を3群全く同じにする。
- T8=E185 T完全互換、stable score降順で一意物理辺代表符号（同点はE185入力順）上位8通常forward実測。T4=全く同じ計算・ランキングの先頭4だけ通常実測（K4）。S8=同一128物理プール全符号で同じ16suffixとスコア計算、物理代表符号をT8と同じ規則で固定してから、独立RNGで全128一意物理辺から一様非復元8抽出（受け手別枠なし、T8の受け手偏りとは違いうる）。選択後の並び順・同点採択E185互換。S8抽出は各親/試行別独立、共通データ・候補生成消費に影響なし。各群の分岐後物理pool差は許容し、同初期第一試行で同一poolと全符号代表、T8完全互換、T4 prefix、S8一意/代表符号/同費用16suffixをテスト。実際の費用は同操作数でも違うので実測。
- 16秒固定。締切を越えた試行はログ別記・断面から除外、追加実行延長禁止。0/8/16秒、72/144試行（reject含む）、128受理を固定記録。未到達除外不可、該当判定保留/G0不成立、得られた時間断面は部分報告。等576候補実測（T8 72試行 vs T4 144試行）は計算量等価ではなく診断。学習384秒＋事前テスト、ベンチ、準備、逐次記録、保存、凍結後監査、集計216秒以内、総CPU600秒硬上限。短時間ベンチで無理なら本実験保留。専用テストを絶対パス指定で本体前実施、G0健全性確認。
- B各親1024=8192、親間原画像/元ID非重複、同親3群共通、全学習/候補選定/採択から隔離。学習前B集合hash固定、全軌跡・断面・コードの凍結コミット確認後にB監査のみ実施。過去監査/選定集合との重複はE185の8136を流用せずE186で再計算し履歴不明数も明示。公式test温存。各断面B正解純増、P正/margin-only/reject、非ゼロ増・B/100、救済・喪失・re-harm、CE/margin、受け手集中、応募/実測Kと一意物理辺数、suffix数、基底＋選抜費・通常実測費、割当/固有画像/巡回、CPU・壁時計を集計。
- G0 全24本、CPU≤600、再現/テスト/候補不足0・K合法一意、必須断面欠測0、画像隔離ゼロ、凍結確認、NaN例外なし。
- G1（順位利用の総効果）16秒T8−S8≧+40、6/8勝、最大寄与親除外後正、等128受理差正。FAILは追加価値未確認で符号が主因という証明ではない。
- G2（実測幅縮小採用）16秒T4−T8≧+40、6/8勝、最大寄与親除外正、等128受理B純増T4/T8≧95%（T8正、さもなくば判定不能）。試行比T4/T8≧1.15を機構確認として別記（採用ゲートではない）。FAILはT4置換STOPのみ。
- G3T8、G3T4を別固定：8→16秒増分合計≧+200、7/8親で厳密正。+250/7正の場合も厳格診断で別記、後半T4−T8を診断。勝=親別差>0、同値は引分。最大寄与除外は比較ごと最大の親を1除外。
- G0/G2/G3T4全PASSでT4暫定採用、G1の結果とは独立。未達ならT4不採用、既存T8維持（G3T8 FAILなら短期伸びの不安を指摘）。G1とG2 FAILで因果やPareto最適性の断定をしない。16秒まで初期短期の3選択層、未知画像/収束/GPUは未検証。

E186をCodexで実装・事前登録・検証する。別枝のみ変更、結果保存確認後dev反映。GPU不要。

## Operational lock
Same external RNG algorithm as E185, prefix 186 (split 1860000, streams [186,j,cycle], draw 18600000+10000*j+i). Zero-based j,i. Rotate T8,T4,S8 left by j mod 3. S8 selects eight distinct draw-order physical IDs using default_rng([186,j,i,8]), then filters the stable representative ranking by membership. All acceptance ties use directed draw ID. Reharm counts once per image across chronological cuts. Missing cuts never contribute to full comparisons. 576 edge contrast is T4 minus T8, later contrast (16s−8s) T4 minus T8. Speed ratio uses total completed attempts.
Setup and preflight seed 5000 use no B scoring. Three warmup steps then six timed from reset per policy. Forecast elapsed setup and benchmark + 384 + 8 times sum of mean trial seconds + 110 s overhead. HOLD before training if estimate >600 or projected trials per mode below 144. Stop after the first step crossing 16s, no extension. Count wall and process seconds for local phases including verification and reporting. Network waits, external GitHub commits and manual documentation excluded. Any short draw or missing required cut fails G0. No dev update.
