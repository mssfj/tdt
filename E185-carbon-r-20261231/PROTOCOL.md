# E185 Carbon-R
Base d7f0d680ff0dc7f3be0cb28fbbab22885558a867 / E184-top8-20261231/DEBATE_E185.md

：Carbon-R（16秒・3群）
- seed185005〜185012、8新規初期親（過去状態digest非重複検証）。各初期状態から独立にT,Q,Uを開始。順序を親番号のmod3で巡回。E184のモデル・Same256・層policy 1/7/13（3つの選択層、ネットワークそのものが3層とは限らない）・Base採択を保持。CPU単スレッド、BP/STEなし。
- E184 steps.pyの実コード確認：drawは8受け手、ゼロ物理辺をラウンドロビン112+16（合計128）、各符号[-1,+1]、unique()はスコア降順stable sort、物理辺tuple[:3]ごとに最初を残し上位16、responseでTop8はその先頭8。よって同じ物理辺の正負同時実測なし。タイブレークはE184のstable入力順（drawで負符号先）をそのまま使う。
- T=E184互換Top8（候補生成とBClip同じ、上位8一意物理辺・代表符号を通常順伝播実測）。Q=同じBClipスコア、128物理辺全体についてE184同様代表符号化・stable順位付け（上位16に予め制限しない）。各8受け手で順位最上位の一意物理辺1つ、欠損時は全体順位で既選択物理辺を除き補填。最終8候補はE184と同じpick順・Base採択の比較を保つよう仕様とテストを明示。U=同一drawの128物理辺プールから受け手内一様1物理辺・独立公平符号、欠損時は残りから一様補填、BClipスコア及び16 suffix forward完全省略。候補の通常実測に必要な基底logits normal forwardは全群に残す。全群8実測・物理ID一意・合法遷移。候補不足時はE184のshort扱いを保存し欠測/不足を報告。K=8厳密な成立をG0で判定。QとUは順位/符号/計算費のセット効果で、TとUは受け手配分も異なる。
- E184のデータ列/候補drawの外生乱数を互換に保ち、同一親・試行で同一データ順・層・受け手seed。Uの物理辺抽出/符号は親×試行×用途別ランダム系列、共通PRNGへの作用ゼロ。第一試行の物理プールとTの本来のBClip shortlist, Qの一意/各受け手/補填, Uの一意/符号/無BClipをテスト。状態差後の合法辺集合相違は自然。
- 学習16秒固定、タイマーは候補生成・BClip（T/Q）・通常順伝播・採択・更新を含む。指定時刻までの最後の完了試行状態。締切をまたぐ試行は別記してその時刻断面から除外、延長はしない。0/8/16秒、72/144試行（reject含む）、128受理。必須断面全24軌跡、未到達はG0不成立、当該断面判定不能、時間断面の部分結果を正直に報告。未到達除外/時間延長禁止。ウォールタイムとは別にCPU時間も記録。384秒本体＋残216秒で計上テスト/ベンチ/準備/保存/凍結後監査/集計、600秒上限。事前短時間ベンチで実行可能性を確認、無理なら開始せずG0保留。
- B各親1024=8192、親間原画像非重複、同親三群共通、全群更新/選定/採択で一切使用しない画像。学習先行B IDハッシュ固定、全軌跡・コード・ログ凍結コミット後にのみB評価。元IDと生画像両方で重複0検証。過去監査・選定重複・不明数を明示、完全独立testと呼ばない。公式test使用なし。
- 各断面、全親合計B純増、親別差、B/100非ゼロ増、P正増・margin-only・reject、非ゼロ増、receiver占有、候補不足補填数・候補Kと一意物理辺数、true lost・re-harm・rescue、割当/ユニーク画像・巡回、CE/margin、実測費を保存。B/100非ゼロ=100*全親B純増/全親非ゼロ増。同時点、対照や分母非正で比率が不適切なら判定不能。B履歴の逐次再使用を許容しつつ必ず開示。

## 主比較ゲート（Bは8親合計、勝=厳密正、同値は引分、最大寄与除外は当該比較の親別最大差を1親除く）
- G0 全親×3群完走、600CPU秒以内、決定的再現・E184互換・K/合法・隔離・必須全断面・凍結検証、NaN/例外なし。
- G1Q（主：受け手固定のBClip政策付加価値）Q−U 16秒≥96、6/8勝、最大寄与除外正、等128受理でも差正。これは辺順位単独の因果ではない。
- G1T（別の事前固定比較：E184標準政策の対Uniform価値）T−Uで同条件（16秒≥96、6/8勝、最大寄与除外正、等128受理差正）。主比較の代用不可。T−Uは配分・順位・符号・計算費を同時に変える。
- G2 Q−T 16秒≥80、6/8勝、最大寄与除外正、16秒B/100非ゼロ増Q≥T。P正増率は採用ゲートではない。
- G3Q Qの8→16秒純増正、6/8非後退、等144試行B純増Q≥Tの95%（T非正は判定不能）。G3T Tの8→16秒純増正、6/8非後退。両群を事前固定して独立報告、後から有利な群の選択なし。
- Q暫定採用=G0/G1Q/G2/G3Q全PASS。G1Tも必ず別記（黒白の代用なし）。Qが採用基準未達、G0/G1T/G3T全PASSならT維持。その他は新政策採用保留、E184のT結果と併記し次の検証へ。ゲートFAILは因果や無効性の証明ではない。Q−U/T−Uの時間と等受理差を分けて診断。Cap2や別閾値を事後追加しない。

実行前、Codexで正確な事前登録・ソースの互換性・予算を確認、別枝のみに変更、実行結果保存してdevへ非force反映確認を行う。実験は未実施。


## Operational details
E184 external RNG algorithm, prefix 185 (split 1850000, streams [185,j,cycle], draw 18500000+10000*j+i). Zero-based j,i. Rotate T,Q,U left by j mod 3. Q sorts the final representatives by global stable rank, fills from unselected representatives. U samples from even draw IDs by receiver order then fills without replacement, adds independent fair bits, sorts IDs. Independent generators [185,j,i,0] and [185,j,i,1]. All acceptance ties use directed draw ID. Reharm counts once per image across chronological cuts. Missing cuts do not contribute to a full comparison.
Setup and preflight seed 5000 use no B scoring. Three warmup steps then six timed from reset per policy. Estimate elapsed setup and bench + 384 + 8 times sum of mean trial seconds + 110 s overhead. HOLD before training if estimate >600 or projected trials per mode below 144. Do not extend or filter on achieved acceptances. Count both wall and process seconds for local phases including verification and reporting. Network waits, external GitHub commits and human-readable documentation excluded. An incomplete trajectory or any short draw fails G0. No automatic promotion to dev.
