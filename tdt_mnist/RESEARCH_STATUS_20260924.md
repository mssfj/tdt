## E159 完了

統計継承/リセット/再構成/対角補正×3親×3抽出の36走と監査/ZIP完了。結果doc/TDT-v6.0_E159_統計更新と抽出再現性.md。親別平均・抽出間分散を区別。長期実験は自動開始していない。

## E159 起動（2026-09-28）

4条件(carry/reset/rebuild/corrected)×3親×3抽出、各180秒の36走。E158原親seed6/7/8を使用。親平均と抽出間分散を区別する。4条件の学習・監査・集計smoke通過。tmux tdt-e159、ログ/tmp/e159-run.log、正本results/e159-v60-20260928/。詳細E159_HISTORY_EXTRACTION_PROTOCOL.md、HANDOFF_E159_20260928.md。重複起動しない。長期実験は自動開始しない。

## E158 完了

補正の再現確認。段階ごとのgateと条件付き進行結果はresults/e158-v60-20260927/phase*/README.md、FINAL_STATUS参照。監査/ZIP完了、最終採用なし。

## E158 起動（2026-09-27）

E157初期full/後期diagonalの再現確認。phase1はcarry/rebuild/corrected×2段階×3seedの18走、各180秒。両対照への事前基準通過時のみ新規seed6/7/8の親生成・再確認、さらに通過時のみ3600秒比較へ自動進行。詳細E158_CONFIRMATION_PROTOCOL.mdとHANDOFF_E158_20260927.md。正本results/e158-v60-20260927/、tmux tdt-e158、ログ/tmp/e158-run.log。重複起動しない。

## E157 完了

入力二次モーメント補正の固定状態診断と27連続走、監査/ZIP完了。結果doc/TDT-v6.0_E157_入力二次モーメント補正.md。最終採用なし。

## E157 起動（2026-09-27）

入力二次モーメント補正3方式を、36状態の候補診断と27走×180秒で比較。全方式同じ8バッチで統計再構成、費用を時計に含む。3方式の学習・監査・集計保存smoke通過。本番tmux tdt-e157、ログ/tmp/e157-run.log、正本results/e157-v60-20260927/RUNNING.json。詳細HANDOFF_E157_20260927.md。重複起動しない。

## E153–E156 完了

5課題の確認実験120走・固定状態144候補、監査/ZIP完了。各実験の結果: results/e153-e156-v60-20260926/E153〜E156/README.md。原初期化・別課題・同数採否を含む探索比較で最終採用なし。

## E152 完了（2026-09-26）

RMS・生感度・実測精度の27短期連続走と監査を完了。結果: `doc/TDT-v6.0_E152_条件付き候補順位の連続学習.md`。段階別の精度比較、追加計算費用込み。

## 最新状態：E151 条件付き感度と有限変更の順位診断完了

E150の48状態/288固定A、4固有Bずつ1152ペア、7順位を共通全train guardで比較。主Rは同じ全train予測のR該当例、直接Rは副比較。未学習と30/900/3600秒を分けて報告。

学習済み3段階216固定Aの集計：
original_score 採択97、改善取り逃し50/59、train正解差+553/+450、検証正解差+117/+121、検証改善/同数/悪化58/16/23。
conditional_score 採択90、改善取り逃し57/65、train正解差+496/+402、検証正解差+76/+76、検証改善/同数/悪化49/22/19。
conditional_raw 採択99、改善取り逃し48/59、train正解差+600/+521、検証正解差+124/+126、検証改善/同数/悪化57/19/23。
r_ce 採択101、改善取り逃し46/57、train正解差+572/+452、検証正解差+112/+119、検証改善/同数/悪化61/17/23。
r_accuracy 採択120、改善取り逃し27/32、train正解差+790/+671、検証正解差+128/+136、検証改善/同数/悪化66/28/26。
train_accuracy 採択147、改善取り逃し0/0、train正解差+1110/+972、検証正解差+184/+202、検証改善/同数/悪化93/24/30。
r_accuracy_direct 採択120、改善取り逃し27/40、train正解差+790/+671、検証正解差+128/+136、検証改善/同数/悪化66/28/26。

固定状態の仮変更集計で終端精度ではない。全train順位は候補集合内の楽観的上限。実測順位の追加forward費用は記録、保存感度再利用を無料の学習法と扱わない。全監査/ZIP通過。実学習/画像変換/backprop/STE/test/最終採用なし。報告doc/TDT-v6.0_E151_条件付き感度と有限変更の順位.md、一次results/e151-v60-20260926/、分解decomposition.json。完了結果を報告、E151を重複実行しない。E137〜E151未コミット。次実験未開始。

次案E152：同じ候補集合で条件付きRMS/生感度/R直接実測精度再順位付けを、追加費用込み短期連続学習で比較。30/900/3600秒状態を別集計、終端精度主・固定試行副。第2順位以外の統計は共通。未開始。

## 最新状態：E151 条件付き感度順位と実際の三値変更精度順位を開始

ユーザーが提案実験を承認。E150の48状態/288第1変更Aを保存データから再利用。元/条件付き感度順位を交互に使って4固有Bを事前固定、計1152ペア。元RMS/条件付きRMS/生感度/R実測CE/R実測精度/全train精度/R直接forward精度の7順位。全方式に同じ全train精度guard、検証は選択後のみ。Rの主比較は全train予測の該当例抽出で数値形状固定、直接Rは副比較。

事前計画E151_FINITE_PAIR_RANK_PROTOCOL.md、実行diagnose_v60_e151.py、tmux tdt-e151、ログ/tmp/e151-run.log、正本results/e151-v60-20260926/RUNNING.json。CPU200候補集合ケース確認済み。2400秒上限、失敗自動再試行なし、完了監査/ZIP/結果まで追跡、重複起動しない。学習則の診断で画像固有変換/backprop/STE/実学習/testなし。

## 最新状態：E150 条件付き2座標候補生成の固定状態診断完了

3系列×未学習/30秒/900秒/3600秒×層0/3/8/15=48状態、2方式各6固有候補、576ペア。元状態再測定対照と仮変更後再測定を同じP/R・復元統計・測定回数で比較。

initial：B変更71/72、train選択正解差の対照比主/別-336/-320、検証同-44/-52。各段階12固定状態の合計で、終端精度ではない。
early：B変更26/72、train選択正解差の対照比主/別+33/+33、検証同-3/-3。各段階12固定状態の合計で、終端精度ではない。
middle：B変更38/72、train選択正解差の対照比主/別-25/-26、検証同-3/-3。各段階12固定状態の合計で、終端精度ではない。
late：B変更33/72、train選択正解差の対照比主/別-6/-5、検証同+8/+10。各段階12固定状態の合計で、終端精度ではない。

事前機構確認基準{'all_trained_stages_nonnegative': False, 'two_stages_positive': False, 'all_seeds_nonnegative': False, 'passed': False}、学習比較候補None。検証で方式を選んでいない。FINAL_STATUS complete、INTEGRITY_AUDIT passed、全分岐graph/eager・CPU EMA/t・候補独立列挙・R再生成・6固有候補・2隣接変更・親/scale不変・例別再集計・選択・hash・ZIP通過。画像変換/逆伝播/STE/潜在重み/test/実学習なし。

報告doc/TDT-v6.0_E150_条件付き2座標候補生成.md、一次results/e150-v60-20260926/。E150診断を重複実行しない。E137〜E150未コミット。次の実学習は未開始。

次案E151：仮変更A後の固定B集合で、条件付き感度/RMS順位と実際の合法三値変更の精度順位を比較。Rと全trainを分け、代理/有限変更差とbatch差を診断。E126は単独CE順位で別。未実行。

## 最新状態：E150 条件付き2座標候補生成の診断を開始

ユーザー指示により実行。3系列×未学習/30秒/900秒/3600秒×層0/3/8/15=48状態。第1変更A共通、第2感度を元状態で測るoriginal_rerunとA仮適用後で測るconditionalを比較。各Aに別Rを使い、両方式間は同じR。共通P後のEMA/tから全分岐を復元。各6固有候補・2座標変更・1方式7感度測定相当。全train主/別形状評価、train選択後のみ検証。画像固有処理なし。

事前計画E150_CONDITIONAL_PAIR_PROTOCOL.md、実行diagnose_v60_e150.py。12親hash、CPU1200ペア境界/tie/重複回避を確認済み。tmux tdt-e150、ログ/tmp/e150-run.log、正本results/e150-v60-20260926/RUNNING.json。2400秒上限、失敗自動再試行なし。完了監査/ZIP/結果まで追跡、重複起動しない。初期差で後期を隠さず、段階別/親別に機構基準を判定する。test/diagnostic/実学習/最終採用なし。

## 最新状態：E149 三値2座標相互作用診断完了

3後半親×全16層48状態、3方式各6ペア、合計864ペアの単独A/B・同時ABを全train両形状で評価。画像変換/逆伝播/STE/実学習なし。

adjacent：相互作用改善3/288（単独2個とも同数0）、現行nested外のみ改善6/48、同数対照よりtrain正解差平均+0.0000/+0.0000。
dispersed：相互作用改善3/288（単独2個とも同数1）、現行nested外のみ改善8/48、同数対照よりtrain正解差平均+0.2292/+0.1458。
swap：相互作用改善2/288（単独2個とも同数0）、現行nested外のみ改善7/48、同数対照よりtrain正解差平均+0.4375/+0.4583。

事前機構基準による学習比較候補：None。後半固定状態の仮想変更で終端精度改善と呼ばない。検証値で方式選択しない。FINAL_STATUS complete、INTEGRITY_AUDIT passed、全単独/同時コード・例別集計・交換三値個数・現行k2同値・選択・hash・ZIP通過。

未達のため短期学習へ移行せず。相互作用改善8候補のうち両単独同数は1候補だったため、暫定の同数更新案より、仮変更後に感度を測り直して2手目を選ぶ条件付き2座標生成を次案E150とする。測定回数を揃えた元状態再測定対照、初期/中期状態も含める設計。画像固有変更なし。事前基準・結果は不変、次実験未開始。

報告 doc/TDT-v6.0_E149_三値更新の相互作用診断.md、一次 results/e149-v60-20260926/。E149診断を重複起動しない。E137〜E149未コミット。

## 最新状態：E149 三値2座標相互作用の固定状態診断を開始

3親×全16層48状態、各adjacent/dispersed/swap6ペア。各ペアの単独A/B・同時ABを全train主256/別8192で評価。E134保存の監査済み感度/親を使用。現行nested集合も参照。trainのみで選んだ候補を検証へ移し、検証で方式選択しない。画像変換なし、学習則の離散的組合せ問題を検証。初期/中期/別課題はまだ未確認。

事前計画E149_PAIR_INTERACTION_PROTOCOL.md、実行diagnose_v60_e149.py。構造チェックで2状態の負cost座標が21/23だったため、評価前にdispersedプールを存在する負cost座標までと明記（各6ペア維持）。tmux tdt-e149、ログ/tmp/e149-run.log、正本results/e149-v60-20260926/RUNNING.json。2400秒上限、完了監査/ZIP/結果報告まで追跡、重複起動しない。事前機構基準通過時のみ費用込み短期学習へ移行、未達なら結果と次案を提示。test/診断holdout/実学習/最終採用なし。

## 研究目的の再確認と次案変更（ユーザー指示）

研究目的は三値重みニューラルネットワークのbackprop/STEを使わない一般的学習則の開発。MNIST専用の精度向上ではない。旧E149画像平行移動案を優先案から撤回。次案は単独非改善でも同時改善する2座標相互作用の候補被覆診断と、費用を揃えた短期比較。画像依存の変換を導入せず、初期/中期/後期・別課題での再現を段階的に確認する。提案のみ、未実行。詳細 doc/TDT-v6.0_E149_学習則としての次実験案.md。E148は完了済み、再実行しない。

## 最新状態：E148 推論形状に頑健な全train精度採否完了

2026-09-26、3親×2方式各60秒、6run完了。dual対primary終端差+0.000/+0.000/-0.060pp、平均-0.0200（別形状-0.0200）pp、確認基準未達。固定16/32試行平均差{'step16_pp': 0.013333333333331865, 'step32_pp': 0.0}。

primary_guard：試行392、採択31、検証改善/同数/悪化11/9/11、別形状train悪化5。
dual_guard：試行378、採択27、検証改善/同数/悪化11/7/9、別形状train悪化0。

同一対照採択候補の追加条件除外{'accepted': 31, 'would_remove': 5, 'remove_validation_improve': 2, 'remove_validation_equal': 1, 'remove_validation_worse': 2, 'removed_validation_gain': 0}。軌跡を変えた実学習と混同しない。

FINAL_STATUS complete、INTEGRITY_AUDIT passed、全checkpoint/EMA/CPU候補/両形状train採否/全採択検証/終端再測定/望遠和/入力ソースhash/ZIP通過。検証採否/test/最終採用/長期なし。報告 doc/TDT-v6.0_E148_推論形状に頑健な精度採否.md、一次 results/e148-v60-20260926/。完了結果を報告、再起動しない。E137〜E148未コミット。

次案E149は提案P半数に元28×28の上下左右1pixel移動、S/Gは元画像の精度判定。E54は提案と採否両方拡張・CE判定で失敗しており、今回は提案だけ変える狭い再確認。次実験未開始。

## 最新状態：E148 推論形状に頑健な全train精度採否を開始

2026-09-26ユーザー指示。元親3×primary_guard/dual_guard各60秒。CE感度/統計carry/S8192精度選択は共通。主256の全train厳密改善に、dualだけ別8192の全train非悪化を追加。追加費用込み終端精度が主、固定16/32試行副比較。同一対照採択候補への仮想フィルタも診断。

事前計画 E148_NUMERICAL_GUARD_PROTOCOL.md、実行 train_v60_e148.py、tmux tdt-e148、ログ /tmp/e148-run.log、正本 results/e148-v60-20260926/RUNNING.json。2400秒上限、失敗自動再試行なし、完了監査/ZIP/結果報告まで追跡。重複起動しない。検証採否/test/最終採用/長期なし。未達なら候補生成Pだけに軽い平行移動を使う次案を提示、まだ実行しない。

## 最新状態：E147 提案目的×統計再推定の2×2比較完了

2026-09-26、4条件×3親各90秒（再推定費用込み）の12run完了。再推定は固定親16 batch×全16層のEMA再構成。

ce_rebuild 対CE-carry -0.040/+0.020/+0.100pp、平均+0.0267（別+0.0133）、確認基準未達。
sigmoid_carry 対CE-carry +0.000/+0.040/+0.080pp、平均+0.0400（別+0.0200）、確認基準未達。
sigmoid_rebuild 対CE-carry +0.020/+0.000/+0.080pp、平均+0.0333（別+0.0067）、確認基準未達。

費用込み平均再推定効果はCE +0.0267pp、sigmoid -0.0067pp、差の差-0.0333pp。固定32試行はCE再推定+0.0333/sigmoid再推定+0.0267/差の差-0.0067pp。目的整合性だけでなく履歴長/分散も変える比較で、原因の断定はしない。

ce_carry再推定段階平均0.01秒、採択30、検証改善/同数/悪化12/3/15。
ce_rebuild再推定段階平均51.19秒、採択18、検証改善/同数/悪化7/5/6。
sigmoid_carry再推定段階平均0.01秒、採択37、検証改善/同数/悪化12/12/13。
sigmoid_rebuild再推定段階平均51.35秒、採択21、検証改善/同数/悪化7/11/3。

FINAL_STATUS complete、INTEGRITY_AUDIT passed、再推定全gradient CPU再構成/重み不変/同batch再生成/全checkpoint/EMA/目的式/候補/精度採否/終端/全選択train両形状/全採択検証両形状/望遠和/hash/ZIP通過。検証を再推定/採否不使用、test/diagnostic/最終採用/長期なし。完了結果を報告、再起動しない。次実験未登録。

報告 doc/TDT-v6.0_E147_提案目的と統計再推定.md、一次 results/e147-v60-20260926/、factorial_summary.jsonに差の差・費用・集計。E137〜E147未コミット。

## 最新状態：E147 提案目的×統計再推定の2×2比較を開始

2026-09-26ユーザーが提案を承認。ce_carry/ce_rebuild/sigmoid_carry/sigmoid_rebuild×元親3seed各90秒（再推定費用込み）。rebuildは親重みを固定、同じ16 batch×8192で全16層EMAをゼロから16回更新しt=16で学習開始。carryは親統計そのまま。再推定は履歴長・分散も変わるので2×2と固定16/32試行で分離記述。主終端精度、CE改善必須なし。

事前計画 E147_OBJECTIVE_STATISTICS_PROTOCOL.md、実行 train_v60_e147.py。tmux tdt-e147、ログ /tmp/e147-run.log、正本 results/e147-v60-20260926/RUNNING.json、失敗FAILURE.json。3600秒上限、失敗自動再試行なし。再推定gradient/CPU EMA再構成を含む全監査/ZIP/結果報告まで追跡。検証を再推定/採否に不使用、test/diagnostic/最終採用/長期なし。重複起動しない。

## 最新状態：E146 候補生成の目的関数比較完了

2026-09-26、元親3seed×CE/softplus/sigmoid各60秒の9run完了。生成目的だけ変更、S8192精度選択・全train精度guard共通、統計carry。

softplus 対CE -0.060/+0.000/-0.100pp、平均-0.0533（別-0.0800）、基準未達。
sigmoid 対CE +0.080/-0.020/-0.040pp、平均+0.0067（別-0.0133）、基準未達。

ce採択21、検証改善/同数/悪化9/4/8、train正解差合計+86/検証+0。
softplus採択28、検証改善/同数/悪化7/12/9、train正解差合計+91/検証-8。
sigmoid採択23、検証改善/同数/悪化6/13/4、train正解差合計+73/検証+1。

同一初回P/親/EMAから候補差と感度norm/cosを保存記録で確認。CE由来統計を引き継ぐ短期切替なので目的専用統計/原初期化の比較ではない。FINAL_STATUS complete、INTEGRITY_AUDIT passed、CE旧engine全層一致/NumPy目的式/全checkpoint/EMA/候補/採否/全選択train両形状/全採択検証両形状/望遠和/hash/ZIP通過。test/diagnostic/最終採用/長期開始なし。完了結果を報告、再起動しない。次実験未登録。

報告 doc/TDT-v6.0_E146_提案感度の目的関数比較.md、一次 results/e146-v60-20260926/。E137〜E146未コミット。

## 最新状態：E146 候補生成の目的関数比較を開始

2026-09-26ユーザー指示。元親3seed×CE/softplus/sigmoid有限差分感度各60秒。変更は提案目的のみ、統計carry、S8192精度選択・全train50000精度guardは共通。4分割条件/CE vetoなし。候補k/半径/層順/抽出乱数共通。旧E96はreset・CE採否だったため現在条件で再検証。親統計がCE由来で短期混合履歴になる制約を明記。

事前計画 E146_PROPOSAL_OBJECTIVE_PROTOCOL.md、実行 train_v60_e146.py。tmux tdt-e146、ログ /tmp/e146-run.log、正本 results/e146-v60-20260926/RUNNING.json、失敗FAILURE.json。2400秒上限、失敗自動再試行なし。各目的graph構築/監査は時計外費用明記、全監査/ZIP/結果まで追跡。test/diagnostic/最終採用/長期開始なし。重複起動しない。

## 最新状態：E145 分類遷移の相殺と候補順位の診断完了（支持なし）

2026-09-26、E142選択414/初回16試行全候補864、E144採択77件を保存予測から再集計（重複パネルを合算しない）。G=WC-CW、F=WC+CW。G対G/sqrt(F)・G/Fを固定比較、新規学習/推論なし。

E142同一step144状態の主形状選択変更はnormalized5/purity8、平均検証差−.000139/−.000972pp。別形状はいずれも+.000833pp。E144 full_guard採択の同数上位半数比較は主−.005444/−.004611pp、別+.006500/+.000444pp。両形状・親間で安定せず両指標とも学習比較候補基準未達。これらは仮想候補差で新学習の終端精度ではない。

同run・同整数Gで−Fと検証差の層内相関はE144 full_guard主−.049（34件）、quarters主−.168（8件）。相殺の少なさが汎化を予測する仮説を支持せず、逆方向の採用根拠にもならない。閾値調整/最終採用/長期なし。次実験未登録。

FINAL_STATUS complete、INTEGRITY_AUDIT passed、全WC/CW再集計・入力/ソースhash・E144コード終端/望遠和・別実装順位・同数比較・ZIP/SHA通過。報告 doc/TDT-v6.0_E145_分類遷移の相殺と候補順位.md、一次 results/e145-v60-20260926/、図PNG/PDF/CSV保存。test/diagnostic未使用。完了結果をユーザーに報告、再起動しない。E137〜E145未コミット。

## 最新状態：E145 正解化・誤分類化の相殺と順位を診断開始

2026-09-26 ユーザー「次の実験」。E144の分割再現失敗を受け、G=WC-CWに対しG/sqrt(F)、G/F（F=WC+CW）の固定比較。E142選択414/初回16試行全候補864、E144採択77件の保存例別予測を再集計。新規学習/推論なし。主は同一step候補選択144状態、副はE144各run上位半数を同数で比較。runと整数Gの層内で相殺数−Fと検証差の関係も診断。既使用検証なので未知の独立確認ではない。

事前計画 E145_TRANSITION_CANCELLATION_PROTOCOL.md、実行 diagnose_v60_e145.py。tmux tdt-e145、ログ /tmp/e145-run.log、正本 results/e145-v60-20260926/RUNNING.json、失敗FAILURE.json。1200秒上限、失敗自動再試行なし。全監査/図CSV/ZIP/結果報告まで追跡、重複起動しない。test/diagnostic/最終採用/追加長期なし。

## 最新状態：E144 抽出順・分割再現確認完了（再現基準未達）

2026-09-26、元親3×新抽出順/分割2組×2方式各60秒の12run完了。差pp -0.020 / +0.040 / +0.060 / -0.020 / +0.040 / -0.080、3改善/0同数/3悪化、平均+0.0033（別-0.0100）。親比平均+0.0000pp。固定16/32試行差+0.0133/+0.0333。E143発見+.080ppとは別集計。6独立初期化ではない。

full_guard採択51、検証改善/同数/悪化14/16/21、棄却train改善0、train正解差合計+160/検証-1。
quarters_guard採択26、検証改善/同数/悪化7/8/11、棄却train改善72、train正解差合計+137/検証+0。

FINAL_STATUS complete、INTEGRITY_AUDIT passed、全checkpoint/EMA/候補/採否/全選択train両形状群別/全採択検証両形状/望遠和/分割/ソース入力hash/規則AST一致/ZIP検証通過。検証採否/test/diagnostic/最終採用/長期開始なし。完了結果を報告、重複起動しない。次実験未登録。

報告 doc/TDT-v6.0_E144_4分割採否の抽出順分割再現性.md、一次 results/e144-v60-20260926/。E137〜E144未コミット。

## 最新状態：E144 4分割採否の抽出順・分割再現確認を開始

2026-09-26 ユーザー明示指示。元親3seed×新抽出順/分割2反復=6対応組、full_guard対quarters_guard各60秒の12run。unit=2*親seed+反復、抽出1445000+unit、分割1447000+unit、方向1436000+親seed（E143と共通）。E143採否/候補関数AST一致を監査。規則変更なし、E143発見結果と別集計。6独立初期化ではない。

追加6組の平均対照差+.04pp以上・全組非悪化・親比平均非悪化が主256/別8192双方で通れば再現基準通過。固定16/32試行副比較、CE-best別記。検証を採否不使用、test/diagnostic未使用、最終採用/長期なし。

プロトコル E144_PARTITION_REPLICATION_PROTOCOL.md、実行 train_v60_e144.py。tmux tdt-e144、ログ /tmp/e144-run.log、正本 results/e144-v60-20260926/RUNNING.json、失敗FAILURE.json。2400秒上限・失敗自動再試行なし。完了監査・ZIP・結果報告まで追跡、重複起動しない。

## 最新状態：E143 train部分集合の非悪化採否完了・4分割が短期基準通過

2026-09-26、3親×3方式各60秒の9run完了、FINAL_STATUS complete、INTEGRITY_AUDIT passed、ZIP/SHA検証完了。4分割quarters_guardは対full_guard +.12/+.10/+.02pp、平均+.080（別形状+.093）、親比平均+.027ppで主/別形状双方の事前基準通過。固定16/32試行差も+.027/+.033pp。確認候補で最終採用/長期開始ではない。

2分割halves_guard +.08/+.12/−.06pp、平均+.047（別形状+.053）、seed2悪化で基準未達。採択の検証改善/同数/悪化は対照8/5/11（24件）、2分割8/9/7（24）、4分割6/7/3（16）。4分割はtrain改善候補52件を棄却、総試行380対対照398。train正解差合計は対照+73、4分割+60、検証は−8→+4。異なる軌跡の集計なので悪化率差を純粋なフィルタ効果としない。

探索的な同一対照採択24候補への4分割条件は、悪化11中10を除外するが改善8中6も除外する。固定分割は独立holdoutではない。次は抽出順と分割seedを変えた再現確認が妥当、まだ未登録。test/diagnostic/最終採用/追加長期なし。

報告 doc/TDT-v6.0_E143_train部分集合の非悪化採否.md、一次 results/e143-v60-20260926/、事前計画E143_PARTITION_GUARD_PROTOCOL.md。元親carry/候補/採否/全checkpoint/EMA/群集計/全選択train両形状/全採択検証両形状/望遠和/入力ソースhashを監査。完了結果をユーザーへ報告。再起動しない。E137〜E143未コミット。

## 最新状態：E143 train部分集合の非悪化採否を開始

2026-09-26ユーザー「次の実験」。E142を受けfull_guard/halves_guard/quarters_guardの3方式×元親3seed×各60秒。全方式batch8192精度選択、全train50000 guard。対照は全体改善>0、2/4分割はさらに各部分>=0。1437000+seedで固定均等4分割（半分は0+1/2+3併合）。全方式同じ全train推論/群集計、CE vetoなし。主終端精度、step16/32副比較。独立holdoutではない。

事前計画 E143_PARTITION_GUARD_PROTOCOL.md、実行 train_v60_e143.py。tmux tdt-e143、ログ /tmp/e143-run.log、正本 results/e143-v60-20260926/RUNNING.json、失敗FAILURE.json。1800秒上限、失敗自動再試行なし。全監査/ZIP/完了結果まで追跡、重複起動しない。test/diagnostic未使用。

## 最新状態：E142 train改善と検証改善の対応診断完了

2026-09-26、E141選択済み非stay414候補＋最初16試行全候補864件（重複パネル、合算しない）を診断。主対象full_guard/full_accuracy採択54件：検証改善15/同数18/悪化21、train正解差合計+146/検証−6。full_guard27件は9/9/9、train+79/検証+3、Pearson主.405/別.055。full_accuracy27件は6/9/12、train+67/検証−9、Pearson主.005/別.280。併合Pearson.180/Spearman.122。train改善幅を強い検証改善予測量として支持せず。

全候補のPearson .936〜.945はtrain−1614/検証−130例の大幅悪化も含む。追加記述のtrain改善候補に絞るとbatch/full_guard/full_accuracy各n55/54/31、Pearson .073/.241/−.092。過学習原因の確定ではなく、既使用3親・検証5000例・系列依存・分解能の限界がある。検証を採否に使わず学習/test/採用/長期移行なし。

初回は全評価終了後に空の棄却群のbin index型エラー。元のsources/FAILURE.jsonを保存、dtype=boolのみ修正しfinish_v60_e142.pyで保存データから復旧。recovery_sources/RECOVERY.jsonに記録。全監査・各run初回train/validation両形状再測定・ZIP/SHA検証通過、FINAL_STATUS completeが最終正本。FAILURE.jsonだけを見て再起動しない。

報告 doc/TDT-v6.0_E142_train改善と検証改善の対応.md、一次 results/e142-v60-20260926/、図PNG/PDF、候補CSVと予測保存。E137〜E142未コミット。ユーザーへ完了報告する。次実験は未登録。

## 最新状態：E142 train改善と検証改善の対応診断を開始

2026-09-26 ユーザー指示。E141の選択済み非stay414候補を固定再生し、主対象はfull_guard/full_accuracy採択54件。各候補のtrain/validation正解数差・WC/CW・固定bin別検証改善率・Pearson/Spearmanを測る。最初16試行の全非stay候補も別パネル。主256/副8192、新規学習/test/検証採否なし。

プロトコル E142_TRAIN_VALIDATION_TRANSFER_PROTOCOL.md、実行 diagnose_v60_e142.py。tmux tdt-e142、ログ /tmp/e142-run.log、正本 results/e142-v60-20260926/RUNNING.json、失敗FAILURE.json。1800秒上限・失敗自動再試行なし。完了/監査/ZIP/報告まで追跡、重複起動しない。

## 最新状態：E141 全train精度採否の対照実験完了

2026-09-26、3親×3方式×60秒の9run完了。全checkpoint/EMA/候補/採否/終端/全train両形状再評価を監査、FINAL_STATUS complete、INTEGRITY_AUDIT passed。開始だけで終えず完了結果まで追跡済み。再起動しない。

主形状の採択全train悪化：batch_accuracy 18/56（32.1%）、full_guard 0/27、full_accuracy 0/27。棄却非stayの全train改善：batch36/177、full_guard0/127、full_accuracy非stay棄却なし。最初16試行×3親の改善機会取り逃し：15/27、9/27、0/17。軌跡は方式間で異なる。別形状単独の採択悪化は19/56、0/27、2/27、形状依存は残る。

60秒検証精度差：full_guard −.02/+.08/+.08pp、平均+.0467（別形状+.0533）、seed0悪化で基準未達。full_accuracy −.06/−.04/0pp、平均−.0333（別形状−.0267）、固定16/32試行でも−.020/−.040pp。計算費用だけでは悪化を説明できない。全train判定は経験精度の採否ずれを除くが汎化安定改善を保証しない。test/採用/追加長期なし。

報告 doc/TDT-v6.0_E141_全train精度採否の対照実験.md、一次 results/e141-v60-20260926/、ZIP/SHA保存。E137〜E141未コミット。今後も完了次第報告。

## 最新状態：E141 全train精度採否の対照実験を開始

2026-09-26ユーザー指示で開始。batch_accuracy / full_guard / full_accuracy、共通3親×各60秒。提案法固定、精度のみで採否（CE vetoなし）。全train50000判定で採否のずれを減らせるか、固定時間終端＋step16/32を分離比較。全選択候補の全train両形状再評価＋最初16step全7候補で機会の取り逃しを監査。

プロトコル E141_FULL_TRAIN_ACCURACY_PROTOCOL.md。tmux tdt-e141、ログ /tmp/e141-run.log。正本 results/e141-v60-20260926/RUNNING.json、FAILURE.json。1800秒上限、失敗自動再試行なし。完了・監査・報告まで追跡し、開始だけでターンを終えない。重複起動しない。

## 最新状態：E140分類遷移・採否診断完了

2026-09-26、21保存モデル＋E139の非stay選択候補462件を完了、FINAL_STATUS complete、INTEGRITY_AUDIT passed、ZIP検証完了。新規学習/test/採用なし。完了まで追跡してユーザーへ結果報告。再起動しない。

両評価形状で全train精度が改善/悪化する候補：control採択81件中36改善/26悪化/3同数/16形状依存、softplus採択74件中31改善/19悪化/5同数/19形状依存。control棄却151件中53改善、softplus棄却156件中64改善。異なる学習軌跡の候補なので割合差を採否規則だけの因果効果としない。
softplus採択の精度悪化19件中、softplus目的が両形状で改善するもの9件、目的も両形状で悪化するもの7件、残り3件は目的の近傍/形状依存。目的と精度の不一致とbatch採否の不安定さの双方が残る。未知母集団の誤採否率ではなく経験train基準。

E139終端softplus対controlのvalidation WC/CWはu0 5/12（−7例）、u1 11/8（+3）、u2 4/0（+4）、u3 8/9（−1）、u4 12/10（+2）、u5 9/4（+5）。全train正解数差は順に+4/+4/−2/−2/+2/+1例。u0はtrain増・validation減、u2はtrain減・validation増で、単にtrain改善候補の捕捉だけでは汎化精度を説明できない。E138発見とE139追加を合算して採用しない。

報告doc/TDT-v6.0_E140_softplusの分類遷移と採否診断.md、一次results/e140-v60-20260926/、ZIP/SHA256保存。全軌跡終端コード一致、採択差望遠和、初回候補の全train独立NumPy、保存配列からの分類/目的差、入力/ソースhash監査通過。E137〜E140未コミット。次実験は未登録。次回も開始報告だけで終えず完了結果まで追跡する。

---

## 最新状態：E140 softplus分類遷移・採否診断を開始

2026-09-26ユーザー「次の実験を始めてください」によりE140開始。完了まで追跡して結果報告する。E138/E139の不安定な精度差を診断するため、E140_SOFTPLUS_TRANSITIONS_PROTOCOL.mdで対象を新規集計前固定。元親3＋E138 control/softplus6last＋E139両方式12lastの21モデル、E139のS選択済み非stay462候補（採択155/棄却307）を全件再評価。

主は全train正解数差、分類遷移とCE/softplus寄与を補助分解。主256/別8192両形状の改善・悪化・同数・形状依存を区別。全trainの指標自体が悪化する採択と、指標は改善するが精度が悪化する採択を分離する。validationは保存終端モデルのみで候補別評価なし。実軌跡は採択だけ再構成し、終端コード・採択差望遠和を監査。E138とE139を合算して採用しない。新規学習/test/採用/追加長期なし。

tmux tdt-e140/e140、PID75783、ログ/tmp/e140-run.log。進捗正本results/e140-v60-20260926/RUNNING.json、失敗FAILURE.json。1800秒安全上限、失敗自動再試行なし。重複起動しない。完了時全監査/日本語報告/ZIP/SHA256を確認する。

---

## 最新状態：E139完了・以後の実験は完了まで追跡して結果報告

2026-09-26、ユーザー「これ以後の実験は完了次第結果を教えてください」。以後、実験開始だけを報告してターンを終えず、実行を追跡し完了・監査を確認して結果を報告する。開始報告と途中経過は適宜伝える。別途のメッセージ送信ツールによる外部通知は依頼されていない。

E139は全12run完了、FINAL_STATUS complete、INTEGRITY_AUDIT passed、ログE139 COMPLETE, archive verified。softplus対CE対照の追加6組終端精度差pp：−.14/+.06/+.08/−.02/+.04/+.10。平均+.0200、別形状+.0133、4改善2悪化。親別2順平均−.04/+.03/+.07pp。平均+.04pp未満かつ2組悪化で追加抽出順の再現基準未達。E138初回平均+.0733ppは別扱い。改善傾向は残るが、安定した改善として採用/長期移行は支持されない。CEの符号を判定に使わない。

報告doc/TDT-v6.0_E139_softplus採否の抽出順確認.md、一次results/e139-v60-20260925/、ZIP/SHA256保存。全checkpoint・EMA/t・候補・採否・初回SG NumPy・終端再評価・hash監査通過。test/採用/追加長期なし。E139を再起動しない。次実験は未登録。E137〜E139は未コミット。

---

## 最新状態：E139 softplus採否の追加抽出順確認を開始

2026-09-25、ユーザー「次の実験を、開始してください」により開始。E139_SOFTPLUS_ORDER_PROTOCOL.md固定。E138 softplus方式・温度・採否・候補・時間を変えず、元感度終端親3seed×新しいbatch抽出順2通り、control/softplus各30秒、全12run。E138の発見結果は別集計、子モデルを継続せず全run元親コード・統計から復元。

内部u=2*parent_seed+data_order、乱数1395000+u。入力s0〜s5/内部seedはunitであり6独立初期化ではない。主は終端精度：6組平均+.04pp以上、全6組非悪化、親比平均非負を主/別形状で要求。CE改善は要件にしない。親別平均・悪化組数・CE-best/固定stepを別報告。長期採択/test/追加長期自動実行なし。

CPU採否2000ケース通過。E138と同一マージン評価器hash、親hash、発見summary hash照合後に起動。tmux tdt-e139/e139、PID68773、ログ/tmp/e139-run.log。進捗正本results/e139-v60-20260925/RUNNING.json、失敗FAILURE.json。学習約6分＋準備/監査、終了時報告/ZIP/SHA256自動作成。重複起動しない。E137〜E139は未コミット。

---

## 最新状態：E138完了、softplus採否が短期精度基準を通過

2026-09-25、全9run（3seed×3方式各30秒）完了。FINAL_STATUS complete、INTEGRITY_AUDIT passed、ZIP検証完了。test/最終採択/長期自動開始なし。E138を再起動しない。

対照比終端精度差pp：softplus +.10/+.02/+.10、平均+.0733（別形状+.0667）。主/別形状とも平均+.04pp以上・全seed非悪化・親比平均非負を通過し、次の再現確認候補。softplus終端精度97.30/97.44/97.42%、対照97.20/97.42/97.32%。親比+.08/+.02/+.02pp。sigmoid +.04/−.04/+.12、平均+.0400（別形状+.0467）だがseed1悪化で未達。

判定は精度。両候補のCEは対照比で全seed改善したが、それを採用理由にしない。softplusのCE-best精度は97.22/97.38/97.40%、終端とは別扱い。固定32stepのsoftplus差は0/0/+.02ppで、終端差と混ぜない。利用済み終端親からの30秒探索であり長期採用の証拠ではない。次の優先候補は方式を固定したsoftplus採否の新batch抽出順確認。まだ開始していない。

新評価器の3指標を独立NumPy1270例と実モデル初回SG全例で検証。全候補先頭chunk graph/eager厳密一致、元親validation一致、全checkpoint再構成、EMA/t、候補CPU列挙、指標別採否、終端再評価、hash監査を通過。報告doc/TDT-v6.0_E138_後半のマージン採否.md、一次results/e138-v60-20260925/、ZIP/SHA256保存。E137/E138は未コミット。

---

## 最新状態：E138後半マージン採否を開始

2026-09-25、ユーザー「次行きましょう」によりE138開始。E138_MARGIN_DECISION_PROTOCOL.md固定。E137で交互順位の改善が再現しなかったため、候補生成は通常CE感度/nested7に戻して固定し、採否をCE/softplus負margin/sigmoid負marginで比較。元感度終端親3seed・統計継承、各30秒、9run。E42の初期マージン採否、E96の提案感度だけのマージン化とは比較箇所/段階が異なる。

全方式同じ評価器で3指標と予測を同時計算し費用を揃える。採否chunk256、温度1固定。主は固定終端精度で、CE改善は条件にしない。対照比平均+.04pp以上・全seed非悪化・親比平均非負を両評価形状で要求。test/長期自動実行なし。
CPU採否3000ケース、独立NumPy1270例照合通過。tmux tdt-e138/e138、PID67999、ログ/tmp/e138-run.log。進捗正本results/e138-v60-20260925/RUNNING.json、失敗FAILURE.json。重複起動しない。

E137は12run完了、監査/ZIP検証通過。交互方式の追加6組精度差−.10/+.02/+.04/+.06/+.04/−.16pp、平均−.0167pp、別形状−.0233pp。4改善2悪化、親別平均−.04/+.05/−.06pp。E136平均改善は追加抽出順で再現せず、精度基準未達。E137を再起動しない。E137/E138は未コミット。

---

## 最新状態：E137交互方式の抽出順依存を開始

2026-09-25、ユーザー「次の実験を開始してください」によりE137開始。E137_ALTERNATING_ORDER_PROTOCOL.mdを実行前固定。E136の交互順位方式を変更せず、元の感度終端親seed0/1/2それぞれに新データ順2通り。control/alternating各60秒、6対応組・12run。E136の発見結果は分離し、従来の未達判定を変更しない。

内部unit u=2*parent_seed+data_order、乱数1375000+u。入力s0〜s5と内部seed番号はunitであり初期化seed6つではない。config/summary/RUNNINGにparent_seed/data_orderを記録。各runで元親コード/固定scale/全統計を復元。学習条件はE136共通、採否CE・候補7、採用指標は終端精度。6組平均+.04pp以上、全6組非悪化、親比平均非負を主/別形状両方で満たせば追加抽出順で再現。親ごとの平均と悪化組数を報告。長期採用/testなし。

CPU採否2000ケース・unit対応・区間切替照合通過。tmux tdt-e137/e137、PID66495、ログ/tmp/e137-run.log。進捗正本results/e137-v60-20260925/RUNNING.json、失敗FAILURE.json。約12分＋準備/監査、全run後に報告/ZIP/SHA256作成。重複起動しない。E132〜E136はコミット8a0a498/3e9c554でorigin/devへpush済み。E137は未コミット。

---

## 最新状態：E136候補数固定比較完了（以下の開始記録に優先）

2026-09-25、共通親3seed×3方式各60秒の全9run完了。FINAL_STATUS complete、INTEGRITY_AUDIT passed、ログE136 COMPLETE, archive verified。全checkpoint/EMA/t/候補/採否再構成、初回例別集計、終端再評価、親/ソースhash、交互方式と対照のstep16コード/統計完全一致を監査。test/最終採択/追加長期なし。

対照比終端精度差pp：window −.10/+.06/+.02（平均−.0067）、alternating −.06/+.10/+.12（平均+.0533）。別評価形状の平均差もそれぞれ−.0067/+.0533。交互方式の平均改善は閾値+.04ppを超え親比平均も+.04ppだが、seed0で悪化し全seed非悪化を満たさず事前基準未達。CEの符号を不採用理由にしない。平均改善傾向を失敗として消さず記録するが、採用や長期効果確定とはしない。

全方式7候補、実更新133〜140stepで大きな評価費用差を抑えた比較。E135の単純追加より有望な交互使用の兆候だが、異なる時間/RNGの実験間を因果的に直接比較しない。候補生成/採否を安価に保った多様化には検討余地が残る。次の実験は未登録・自動開始していない。

報告doc/TDT-v6.0_E136_候補数固定の順位外探索.md、一次results/e136-v60-20260925/、ZIP/SHA256完備。tmux tdt-e136/e136は終了。重複起動しない。追加pushなし。

---

## 最新状態：E136候補数固定の順位外探索を開始

2026-09-25、ユーザー「次の実験を進めてください」により、E135の候補追加費用と初期多様化の改善を切り分けるE136を開始。E136_FIXED_COUNT_WINDOW_PROTOCOL.mdを実行前固定。共通の感度終端親3seed、統計継承、control/window/alternatingの各60秒、計9run。全方式7候補・同じk集合・CE-S/G・採否chunk256。順位1〜32/33〜64の置換、および16stepごとの交互使用だけを変更。追加候補による費用増を避けるが、採択/guard回数や軌跡の差は残る。

主指標60秒終端精度、対照比3seed平均+.04pp以上・全seed非悪化・親比平均非負、別形状でも同基準通過が次確認候補。CEは採用条件にしない。固定16/32stepとCE-bestは副比較。交互方式の最初16stepコード・統計は対照と完全一致を監査。長期自動開始/testなし。

事前CPU採否3000ケースと区間切替のCPU独立列挙照合通過。tmux tdt-e136/e136、PID62827、ログ/tmp/e136-run.log。進捗正本results/e136-v60-20260925/RUNNING.json、失敗FAILURE.json。重複起動しない。完了はFINAL_STATUS/INTEGRITY_AUDIT/ログのZIP検証を確認。

---

## 最新状態：E135分離短時間比較完了（以下の開始記録に優先）

2026-09-25、3終端親×5条件各30秒、全15run完了。FINAL_STATUS complete、INTEGRITY_AUDIT passed、全ZIP検証完了。重複起動しない。test/最終採択/長期自動実行なし。

主256chunkでの対照比終端精度差pp（seed0/1/2、平均）：
- singles：−.10/−.04/+.02、平均−.040。
- diversity：−.08/−.04/+.04、平均−.0267。
- accuracy：+.06/−.04/−.14、平均−.040。
- accuracy_consensus：−.14/+.04/0、平均−.0333。
安定化の直接比較consensus−accuracy：−.20/+.08/+.14、平均+.0067。全候補・直接比較とも精度の事前基準未達。別8192形状でも判定同じ。CEの符号は判定に使っていない。

固定16step副比較：diversity対control平均+.080pp（+.08/−.02/+.18）、accuracy平均+.0533pp、consensus平均+.0333pp、singles平均−.0067pp。固定30秒では対照/accuracy各69step、候補追加49〜50step、consensus45〜47step。初期の精度差が終端で維持されず、処理費用と軌跡の違いも含むため、全悪化を追加費用だけで説明しない。候補存在の診断から学習改善へ直結しないことを確認。今回の単純追加・方向一致を採用する根拠は得られないが、候補多様化一般の無効性を示したものではない。

報告doc/TDT-v6.0_E135_候補生成と精度採否の分離比較.md、全run/勾配/score/初回例別評価/stepログ/checkpoint/RNG/統計とZIP/SHA256保存。全checkpoint再構成、勾配からのEMA/t、CPU候補順位、採否、初回例別集計、全終端再評価、親/ソースhashの監査通過。採否chunk256は全条件共通で旧8192一括対照と同じ速度比較ではない。新しい実験は未登録、追加pushなし。

---

## 最新状態：E135候補生成と精度採否の分離比較を開始

2026-09-25ユーザー指示「候補の単独分解・多様化と、精度に基づく採否判定の安定化を分けて短時間比較」。E135_SEPARATE_CANDIDATES_ACCURACY_PROTOCOL.mdを実行前固定。E134の感度終端親seed0/1/2と保存統計を復元し、control/singles/diversity/accuracy/accuracy_consensusの5条件各30秒、計15run。単独分解・順位外追加はCE採否を共通とし、精度S/G・2組方向一致S/Gは通常候補を共通とする。合成条件なし。

全条件の採否forwardをchunk256で統一。旧8192一括対照の速度再現ではない。主は同30秒終端validation精度、16stepを副比較、CE-bestを別保存。候補生成/追加評価を時計内に含む。3seed平均対照差+.04pp以上、全seed非悪化、親に対する平均差非負を次確認候補の基準とする。終端別形状診断で基準判定が変わる場合は保留。CE改善は条件にしない。精度安定化はaccuracy_consensus対accuracyを直接比較。

採否CPU独立列挙5000ケース通過。tmux tdt-e135/e135、PID59085、ログ/tmp/e135-run.log。進捗正本results/e135-v60-20260925/RUNNING.json、失敗FAILURE.json。全15run後に全checkpoint/EMA/採否再構成・終端再評価・ZIP監査。testなし、短期の結果で最終採択しない、長期自動開始なし。重複起動しない。

---

## 最新状態：E134診断完了（以下の開始記録に優先）

2026-09-25、全48単位（感度方式終端3seed×16層）、1728候補枠を完了。FINAL_STATUS complete、INTEGRITY_AUDIT passed、ログE134 COMPLETE, archive verified。候補評価418.6秒＋監査/包装。重み更新/testなし。tmux tdt-e134/e134は終了、再起動しない。

両評価形状で全train精度が改善する候補：通常集合内に36/48単位、通常にはなく拡張集合だけに12/48、両方未発見0。通常に改善がある36単位のうち34単位では、現行CE-S/Gの最終仮想状態が頑健な精度改善にならない。候補集合不足と採否の見落としの両方を確認。有限探索の経験train精度の結果で、全近傍の局所最適/未知母集団への優位性は主張しない。

train主形状の最大正解数で選ぶoracleの1単位平均train改善は通常4.667例、拡張8.8125例。ただしvalidationは通常−.1875例、拡張+.0625例に縮小しseed/形状で符号変化。独立した仮想変更の平均であり累積学習効果ではない。精度S/Gへの単純置換もtrain平均0例、validation平均−.2917例で安定改善なし。診断oracleによる手法採用なし。validationはtrainで選んだ4規則のみであり、全候補のvalidation最良状態や改善存在を網羅していない。

次の検討は候補の単独分解/多様化と精度推定の安定化を切り分けた短い学習対照比較。候補数拡張のみやCEから精度S/Gへの単純置換の採用は今回だけでは支持しない。新規長期実験は開始していない。

報告doc/TDT-v6.0_E134_精度改善候補の存在と候補集合.md、ZIP/SHA256、一次results/e134-v60-20260925/。実験前条件E134_CANDIDATE_COVERAGE_PROTOCOL.md。追加push未実施。

---

## 最新状態：E134精度改善候補の診断を開始（以下の記録に優先）

2026-09-25、ユーザー「④ 改善候補がないのか、候補集合に入っていないのか」を調べる指示。精度を採用主基準とする指示を維持。E134_CANDIDATE_COVERAGE_PROTOCOL.mdを実行前固定。E132/E133のmoment_control終端seed0/1/2・保存統計を復元、各16層で通常6候補と拡張5family×6候補、計1728候補の反実仮想診断。全train精度の改善を主指標とし、CEは補助。通常集合内の見落とし/集合外の改善/検査範囲で未発見を分ける。trainだけで選んだ4規則の状態をvalidation確認。全train oracleは楽観的診断上限で実用的採用根拠ではない。

tmux tdt-e134/e134、PID55585、ログ/tmp/e134-run.log。進行正本results/e134-v60-20260925/RUNNING.json、失敗FAILURE.json。48単位または1800秒で停止、重複起動しない。学習・testなし。

E133は全8run完了、監査/ZIP検証通過。E62の追加seed1/2終端精度差+.28/+.34pp、平均+.31pp、両seed CE改善で再現基準通過。E104は−.08/+.04pp、平均−.02ppで未達（CE-best精度平均+.08ppとは分ける）。正式採択/testなし。E133結果doc/TDT-v6.0_E133_長期追加seedとmargin診断.md。E133を再起動しない。

---

## 最新状態：E133開始（以下のE132完了記録に優先）

2026-09-24、ユーザー「OK実験を開始してください」により開始。tmux socket tdt-e133/session e133、PID49993、ログ/tmp/e133-run.log。進行正本results/e133-v60-20260924/RUNNING.json、失敗時FAILURE.json。重複起動しない。

E62/direct_control、E104/moment_controlを原初期化seed1/2で各3600秒、計8runを順次実行。固定終端精度を主指標、CE-bestとCEを分離。確認2seed平均終端精度差+.04pp以上かつ両seed非悪化が事前基準。E132のseed0は発見結果として別集計。E66の追加長期学習は今回含めない。testなし。E133_CONFIRMATION_PROTOCOL.mdに条件を固定、入力・ソースを凍結。

先行seed0診断は完了、独立監査passed。E66の終端validation精度差はchunk256/1024/8192で+.04/+.02/0pp：微小優位は形状に頑健ではない。E104の終端差は+.24/+.24/+.22pp、全形状でCE悪化。主chunk256では正解化58例・誤分類化46例、CE寄与はCC+.000696947、WC−.018665182、CW+.013491582、WW+.009314495。分類遷移群の合計CEは改善するが、誤分類維持群の悪化で全体CE+.004837841。因果機序の証明ではない。詳細results/e133-v60-20260924/diagnostics/s0/README.md。

E132の全段階数値監査は同一実装hashを検証して参照（再測定ではない）。各追加run初回graph/eager一致を確認し、全8run終了時に全checkpoint・採否/work・統計移行を監査し報告/ZIPを作成する。現在は長期実行中で完了未確認。成果の追加pushは未実施。

---

## 最新状態：E132全5条件完了（以下の実行中記録に優先）

進捗確認で全5条件の各3600秒完了を確認。RUNNING.json/FINAL_STATUS.json complete、INTEGRITY_AUDIT.json passed、ログに全アーカイブCRC/SHA256検証完了。tmux/python終了は正常完了による。追加seed/testなし。

- direct_control：終端96.74%/CE .112163384、CE-best同じ。
- e62_memory：終端97.12%/CE .096565186、CE-best97.10%/CE .095830041。対応対照に終端精度+.38pp、CEも改善。
- moment_control：終端97.22%/CE .084576088、CE-best97.38%/CE .083008745。
- e66_batch2048：終端97.26%/CE .097491607、CE-best97.34%/CE .089566330。対応対照に終端精度+.04pp、CE悪化。微小差2例、CE-best精度は−.04pp。
- e104_initial_pooled：終端97.46%/CE .089413930、CE-best97.52%/CE .088464439。対応対照に終端精度+.24pp、CE悪化。

凍結の終端精度+.04pp基準では3候補とも追加seed確認候補だが、単一seed/固定1時間の結果。方式採択なし、STE98.10%未達。E62は直接辺対照との比較で、他系列との絶対値だけで優劣を決めない。E66は最小閾値に一致するだけで頑健性は未確認。

原初期化からの全5runのコード再構成、統計移行、S/G採否/work、CSV CE選択、入力/ソースhashを独立監査済み。最初の対照のみ中断から復旧し、復旧注記・未確定80step等は保存済み。

結果doc/TDT-v6.0_E132_固定1時間長期比較.md、ZIP/SHA256、results/e132-v60-20260924/summary.json/FINAL_STATUS.json。次番号E133未登録・未実施。再起動しない。E132完了成果は前回pushには含まれていない。

---

## 最新状態：E132を明示再開（以下の中断記録に優先）

2026-09-24、ユーザー再開指示により復旧。tmux socket名tdt-e132、session e132、PID36963。ログ/tmp/e132-resume.log。RUNNING.jsonが進行の正本、RESUME_FAILURE.jsonが復旧処理の失敗記録。最終完了はFINAL_STATUS.jsonとINTEGRITY_AUDIT.jsonで確認。重複起動しない。

- 最初のdirect_controlはlatest.pt step32742/3036.174599秒/stage2から継続。残り563.825401秒、続いて未開始4条件を凍結学習器で各3600秒。条件・seed・RNG・対照・CE/精度判定変更なし。
- 全32742stepのS/G採否・三値更新・workを独立再構成しlatest/bestコード完全一致。復元後validation（96.80%/CE .114271757）とbest、RNG往復照合通過。元統計は直接辺対照のため全層None。
- 元のcheckpoint/CSV/JSONL/進捗/ログをresults/e132-v60-20260924/resume_history/resume-20260924-01/へ複製・SHA256保存。checkpoint後80stepはuncommitted_steps.jsonlへ保全し、実働ログをcheckpoint位置へ戻して再計算。元データは消していない。
- 実装resume_v60_e132.py、実行復旧注記E132_RESUME_NOTE.md。同履歴に凍結コピー。元sources/source_hashesは不変。PREFIX_AUDIT.json/RESTORE_AUDIT.json保存。
- データ再ロード/graph復元・監査は追加費用として時計外に記録。元の未保存準備費用/80step等の計算時間は不明として記録し、0としない。中断なしの逐次実行と完全同一の時計を主張しない。
- fcntlロックで多重起動禁止。終了時は既存finish_v60_e132.finishで全5run監査/報告/ZIPを作成する。自動再試行なし。旧セッション15630/PID32049は停止済みで使わない。

---

## 最新状態：E132中断を確認（以下の起動記録に優先）

2026-09-24 10:53 UTCの進捗確認時、PID32049と実行セッション15630が消失。Python学習プロセスなし。FAILURE.json/tracebackなし、原因不明。RUNNING.jsonをinterruptedへ訂正し、INTERRUPTION.jsonに元進捗保存。自動再起動なし。

最初のdirect_controlが3036.175秒（50分36秒）で最後の保存。最新checkpointとログのmtimeは09:53:11 UTC。step32742、validation96.80%/CE0.114271757。CE-bestは96.82%/CE0.112691770（2975.942秒）。1時間終端に未達でsummary/lastなし、完了0/5。候補E62/E66/E104とmoment対照は未開始。

latest.ptにコード/scale/統計/RNG/段階を保存済み。再開時は凍結条件を維持し、checkpoint以降の未確定ログを区別して残時間を継続する実装・監査が必要。最初から上書き実行しない。停止原因を環境制限等と断定しない。

---

## 最新状態：E132長期実験開始（以下の過去記録に優先）

ユーザーの「長期実験は開始して」によりE132を起動。進行の正本はresults/e132-v60-20260924/RUNNING.json、完了はFINAL_STATUS.json、異常はFAILURE.json。実行セッション15630、PID32049、ログ/tmp/e132-run.log。重複起動しない。初回nohupは結果作成前に保持されず、継続セッション起動へ変更した（LAUNCH.json）。

事前固定E132_LONG_PROTOCOL.md。初期化seed0、原初期化から5条件各3600秒、計約5時間＋監査準備。実行順direct_control→e62_memory→moment_control→e66_batch2048→e104_initial_pooled。3候補を合成しない。

- E62対照/候補：最初30秒共通direct64 B128、30秒B2048（候補のみmemory EMA.5）、900秒B8192（候補履歴空から）。
- moment対照：0秒B128/r.05、30秒B512/reset、60秒同条件carry、900秒B8192/r.01/reset。
- E66：60〜900秒だけB2048/carry、以後共通。
- E104：最初30秒のみpooled同時更新、以後共通単層RMS。
- 全方式終端3600秒精度が一次、CE-best別保存、CE停滞打切りなし。候補が対応対照より終端精度+.04pp以上なら次seed候補。追加seed/test自動実行なし。旧E71は異なる条件なので参考。
- 全使用計算器の事前数値監査後に学習。30秒ごとlatest.pt/CSV/進捗、全step JSONL、初期・段階境界・best/last・統計/RNG保存。
- train_v60_e132.pyが終了時にfinish_v60_e132.pyを呼び、全checkpoint再構成監査→報告doc/TDT-v6.0_E132_固定1時間長期比較.md→ZIP/SHA256を自動作成する。途中でsource/条件を変更しない。失敗時自動再実行しない。

---

## 最新状態：E131短時間再確認完了（以下の実行中記録に優先）

E80/E62/E66/E104の対照候補×3組、全24run各30秒終了、process exit0。全24軌跡のbest/last完全再構成・初期統計・層別t・三値/scale・S/G採否・work・CSV選択・親/ソースSHA256の独立監査通過。長期実験/test0。次番号E132は未登録・未実施。

- E80 innovation未達：終端精度差−.30/−.34/−.40pp、平均−.347pp/CE+.004249。CE-best平均−.153pp/CE+.002403。seed5だけCE-best精度+.18pp/CE悪化だが終端精度−.40pp。
- E62 EMA0.5通過：終端精度差+.42/+.32/+.80pp、平均+.513pp/CE−.018373。CE-bestも同じ。
- E66 B2048carry通過：終端精度差+.06/+.06/+.32pp、平均+.147pp/CE−.008504。CE-best平均+.160pp/CE−.008013。
- E104 pooled通過：終端精度差+.04/+1.08/+.26pp、平均+.460pp/CE−.019081。CE-bestも同じ。
- 規則は終端精度平均+.10pp以上/2組以上正/最悪−.20pp以上を実行前固定し、CE悪化だけでは除外しない。通過3系列は全組で終端精度/CE改善。閾値変更なし。
- E80/E104は当該系列で未確認の原初期化seed3/4/5（seed3は別系列で利用歴あり）。E62/E66は既存3親の新データ順確認で親・validationを再利用。長期・STE優位の証明ではない。3系列の組合せも未検証。
- 次の長期候補はE62/E66/E104。ただし原初期化からの方式・段階スケジュール・精度とCEのcheckpoint/停止規則を別途固定する。E131では自動長期化していない。
- 計画E131_RESCREEN_PROTOCOL.md、実装train_v60_e131.py/e131_family*.py、監査report_v60_e131.py、包装package_v60_e131.py。一次結果results/e131-v60-20260924/。報告../doc/TDT-v6.0_E131_精度CE分離再確認.md。親・凍結ソース・全step・checkpoint・CSV・図・ZIP/SHA256保存。

---

## 最新状態：E131短時間再確認を実行中（以下に優先）

E80/E62/E66/E104×対照候補×3組の24run各30秒を事前固定して実行中。プロセスtrain_v60_e131.py、ログ/tmp/e131-run.log、一次結果results/e131-v60-20260924/。重複起動しない。E131_RESCREEN_PROTOCOL.mdとsourcesを凍結済み。全24runが終わるまで途中結果で打ち切らない。自動長期延長なし。

E80は3組終了・終端精度平均差−0.347ppで未達。E62は3組終了・全組両指標改善、精度平均差+0.513pp/CE差−0.018373で短期再確認通過。E66/E104は未判定。summary.json/INTEGRITY_AUDIT.jsonは完了済みrunのみの途中監査であり、全体完了はTRAINING_FINISHED.json（24run）とFINAL_STATUS.jsonを確認する。

実装e131_family{80,62,66,104}.py、統括train_v60_e131.py、監査report_v60_e131.py、報告包装package_v60_e131.py。親とソースSHA256を保存。E80/E104のseed3/4/5は当該系列で未確認という意味で、seed3は他系列で利用歴あり（SEED_SCOPE_NOTE.json）。E62/E66は既存3親で新データ順の条件付き確認。テスト0。

---

## 最新状態：E130過去選抜レビュー完了（以下の過去記録に優先）

ユーザーのE128を踏まえた過去実験再点検を実施。E31〜E129に対応する104結果root、best/final336run、曲線313run、対照190組。元資料1450ファイルの複製SHA256と独立抽出監査済み。新規学習・モデル評価・test0。過去合否は変更なし。次番号E131は未登録・未実施。

- 再検討候補あり。ただし有効な長期手法を取りこぼしたと確定はできない。不採択を無効の証明と読まない。
- E80 innovation：CE-best精度+0.32pp、CE+.001511でCE条件だけが初回落選理由。ただし終端精度差0。精度優先の短い追加確認候補。
- E62 EMA0.5：中間精度差+.42/0/+.16pp、CE全改善。初期E61も全seed改善。同率seedで止まった。E66 B2048carry：best精度差+.48/+.26/−.08pp、CE全改善、終端なら+.48/+.36/+.02pp。E104 pooled：+.34/+.90/−.26pp、CE全改善だがseed依存が残る。これらは複数seedの再確認優先候補。
- E95 d025：+.04/+.06/0pp、CE全改善だが同じ親のデータ順比較で微小。E123指数.5はbest同率/CE改善で止まったが終端では優位が弱い。指数0完全解除は終端97.54対対照97.40%、CEも対照より改善、親CEより悪い。完全解除の追加データ順/統計継承は未確認。
- E108 worst、E118 s10も精度改善/CE悪化。E118の最大観測精度は正式bestに置換しない。E72は一部CEだけ悪化でも別seed両指標悪化がある。
- E81→E82→E84、E109関連→E110/111→E112、E120/121→E122は長期済みの系列。厳密な同一派生条件まで全て確認済みとはしない。
- E128/E129を踏まえ、精度とCE、固定終端とCE-best、統計reset/carry、数値形状の感度を分けた事前固定の短い追試で絞る案を報告。即時の一括長期化はしていない。
- 報告：../doc/TDT-v6.0_E130_過去選抜の再点検.md。一次結果results/e130-v60-20260924/。coverage/runs/paired_comparisons JSON/CSV、元資料、ソース、独立監査、ZIP/SHA256保存。実装review_v60_e130.py、audit_v60_e130.py、package_v60_e130.py。

---

## 最新状態：E129完了（以下の過去記録に優先）

ユーザー指定の③統計resetが後半比較を不利にしていないかを検証。E71 seed0 bestからE126のrms/同batch/別batch×reset/carryを各30秒、6条件。全run exit0、全軌跡独立監査済み。次番号E130は未登録・未実施。

- 全16層first/second/t653の完全復元と次のEMA更新をNumPy照合。reset t0、継承t653。同じ乱数/層順でstep64も固定評価（各層t4対657）。親の乱数位置までの完全resumeではない。
- CE-best精度は全6条件97.64%。別batchcarryだけbest CE0.076365374（親0.076370007）とごく微小改善、精度は同じ。事前基準未達、追加データ順・長時間なし。
- 終端reset→carry：rms精度97.58→97.72%、CE .078011908→.077269082。同batch97.54→97.56%、CE .077101101→.076891109。別batch97.60→97.58%、CE .076571572→.076989946。
- step64のcarry−reset CE差：rms +.000067979、同batch +.000385910、別batch +.000062215。精度差+0.14/−0.06/−0.02pp。継承が一律有利ではなく指標・方式・時点に依存。
- resetは軌跡を変えるが、後半未達の全原因とは確認できず、無害も証明していない。E123/E122親には未検証。短期単一親・数値感度の限界あり。過去E105の標準carry/resetもbest親のままだったが別比較として扱う。
- 全方式のbest/step64/lastを記録座標から完全再構成。統計初期値/層別t/固定scale/合法更新/S選択/G採否/work/CE選択を検証。依存ソース・親SHA256・ZIP CRC/全SHA256検証済み。
- 計画：E129_STATISTICS_RESET_PROTOCOL.md。実装：train_v60_e129.py、report_v60_e129.py、package_v60_e129.py。一次結果：results/e129-v60-20260924/。
- 報告：../doc/TDT-v6.0_E129_後半統計reset比較.md。共通親統計/checkpoint・依存ソース・全step・監査・ZIP/SHA256保存。test0・方式採択なし。

---

## 最新状態：E128完了（以下の過去記録に優先）

ユーザー指定のCE改善と正解化・誤分類化の関係を保存配列で解析。5終端比較×train/validation、74候補、主/別chunk計163組を独立監査。新規学習・モデル評価・test利用0。次番号E129は未登録・未実施。

- E126別batch終端train（主chunk256）：正解化29/誤分類化31、CE差−0.000206042。正解維持の寄与−0.000111249、誤分類維持−0.000081027。正誤不変例でのCE変化と分類遷移が相殺する。
- 重要な補足：同じ終端のtrain誤分類差はchunk256で+2、chunk8192で−3。E127の+2は主形状の値であり頑健な精度悪化とは解釈しない。CEは両形状で改善。別batch採択step13/47は両形状でCE改善・誤分類増で、不一致自体は残る。
- 別batch採択7件は全てCE改善、主形状では誤分類減3/同数1/増3（別形状4/1/2）。全74候補でCE分類の形状依存3件、誤分類差符号の形状依存14件。
- E71 trainは161例正解化/101例誤分類化、validationは19/19。正解数が同じでもCEは変わる。best選択の影響・単一seed・条件付き候補の制限あり。
- E127 manifestに対し91入力のSHA256一致、実採択のCE/誤分類数差の累積=終端差を両形状で監査。ZIP CRC/全SHA256検証済み。
- 計画：E128_CE_TRANSITIONS_PROTOCOL.md。実装：analyze_v60_e128.py、audit_v60_e128.py、package_v60_e128.py。
- 一次結果：results/e128-v60-20260924/。報告：../doc/TDT-v6.0_E128_CE改善と分類遷移.md。図・入力配列・ソース・ZIP/SHA256を保存。

方式採択・最終精度改善の主張なし。CEだけのguard改善は精度向上の保証にならず、誤分類数だけへの置換も未検証。次の候補は固定評価形状とクラス間margin保存を伴う事前固定実験。E128は完了済みなので再起動しない。

---

## 最新状態：E127完了（以下の過去記録に優先）

ユーザー指定の①全train適合と②guard採否をE127で実施。新規学習0、test/diagnostic holdout0。保存8モデルとE126でguardに渡った74候補を全件評価、exit0。次番号E128は未登録・未実施。

- E71 best train99.144%/CE0.032379、validation97.64%/CE0.076370。STE best train99.074%/CE0.028897、validation98.10%/CE0.063218。E71はtrain精度で既にSTE以上だがCEは高く、適合不足だけの説明は不十分。
- E71 best→last: train CE−0.003120667、validation CE+0.001661117。E122 best→lastもtrain改善/validation悪化。bestはvalidation CE選択なので選択の影響に注意。
- E126同batch: 採択9件中4件が全train悪化、頑健な棄却25件中13件が全train改善。別batch: 採択7件全て全train改善、頑健な棄却30件中5件が全train改善。棄却3件はchunk256/8192で分類が変わり頑健集計から除外。
- E126別batch終端はtrain CE−0.000206042、validation CE+0.000201567。train/validation誤分類とも2枚増加。CE低下と精度改善は同じではない。guardの緩和や全train改善だけで最終精度が上がるとは判断しない。
- 80異なるコード状態の全train損失/予測を保存。S/Gの再現損失差0、lastコード/scale完全一致、採択train差合計=終端−親（誤差0）。独立例別配列集計・SHA256・両chunkでの差合計を検証。データ準備後22.296秒（集計/保存作業は別）。
- 計画/実装: E127_FIT_GUARD_PROTOCOL.md、diagnose_v60_e127.py。集計/保存: report_v60_e127.py、package_v60_e127.py。
- 一次結果: results/e127-v60-20260924/summary.json、guard_decisions.csv、evaluations/*.npz、RUNTIME_AUDIT.json、INTEGRITY_AUDIT.json、FINAL_STATUS.json。STE s0 best/summaryは既存ZIPから復元し既存SHA256一致済み。
- 報告: ../doc/TDT-v6.0_E127_全train適合と採否診断.md、図・ZIP/SHA256を保存。凍結入力とソースを同梱。

全trainは経験目的でP/R/S/Gを含み未知母集団ではない。②はE126実測方式の選択後非ゼロ候補だけ（rmsは更新座標記録がなく終端比較のみ）。選択段階の見落とし率やshortlist外は未評価。最終方式の採択なし・STE超え未達。次は例別CEと正解化/誤分類化の集中や学習経路の違いの整理が候補。実験は別番号で事前固定し、完了済みE127を再起動しない。

---

## 最新状態：E126完了（以下のE125以前の記録に優先）

ユーザーの「次の実験を進めてください」によりE126を実施。初回3条件完了、プロセスexit0、failed_short_screen。次番号E127は未登録・未実施。

- E71 seed0 CE-bestを共通親にRMS対照、同batchで通常FP32再順位付け、別非重複batchで通常FP32再順位付けを各30秒学習。再順位付けはq上位16+上位32外から16座標の混合候補、最良合法方向の単独変更を通常full forwardで測定。S選択/独立Gは維持。
- 全3条件のCE-bestはstep0の親、validation精度97.64%、CE0.07637000694274902。step数134/111/111、採択数19/9/7、変更数60/26/18。親より+0.04pp等の事前基準を満たさず、追加データ順確認・長時間延長なし、test0。
- CPU48ケース、各条件全16層の共通監査、実測方式のP/R両batch全16層33単独候補と再構成候補のeager FP32照合を通過。保存stepから実測方式のモデルを再構成しbest/last一致、CSV CE選択、全step採否・work、固定scale/三値状態を独立検証。
- 一次結果: results/e126-v60-20260924/FINAL_STATUS.json、FINAL_DECISION.json、INTEGRITY_AUDIT.json。各runのsteps.jsonに採否と候補記録。
- 計画/実装: E126_EXACT_RERANK_PROTOCOL.md、E126_PARENT.json、train_v60_e126.py、exact_rerank_v60.py、audit_v60_e126.py。集計/保存: report_v60_e126.py、package_v60_e126.py。
- 報告: ../doc/TDT-v6.0_E126_実測再順位付け.md。学習曲線・ZIP/SHA256保存、CRCと全内容SHA256を検証済み。
- 今回の否定結果は同一親・単一データ順・各30秒の構成に限る。通常FP32再順位付け全般の不可能性を示さない。最終精度基準は引き続きE71、STE超え未達。

新規実験前にps/確定statusを確認。E126を再起動せず、凍結sources・親・結果を保持する。

---

## 最新状態：E125完了（E124記録に優先）

ユーザーの「e124は完了ですか？完了ならe125へ進めてください」に基づきE125を完了。E124/E125のプロセスはexit0確認済み。次番号E126は未登録・未実施。

- E125: history_followup_criterion_not_met。固定したE71/E122で履歴1/8/32、96対応単位×3条件＝288条件、25,344候補batch評価。重み更新・validation/test/diagnostic holdout評価0。
- 8→32の上位単独候補R改善率：E71 28.9→35.7%、E122 36.2→37.0%。主指標（平均R-CE差）が改善した抽出はE71 1/3、E122 2/3。全抽出での改善を要求する基準は未達。
- E71の非採択を含む平均仮想更新R-CE差は改善したが、E122では悪化した。履歴延長だけで安定改善できるとは確認できず、学習則採択なし。
- 全体時計779.573秒（データ準備後）。独立監査済み。保存時FP32差分とFP64再計算の微小差19件を検出したが、全件FP32算術と厳密一致、最大1.49e-8、半ULP以内、符号不変。一次結果・採否・事前基準の変更なし。詳細NUMERICAL_AUDIT_NOTE.md。
- 一次結果: results/e125-v60-20260924/FINAL_STATUS.json、summary.json、FINAL_DECISION.json、INTEGRITY_AUDIT.json。
- 計画/実装: E125_HISTORY_DIAGNOSTIC_PROTOCOL.md、diagnose_v60_e125.py。集計/保存: report_v60_e125.py、package_v60_e125.py。
- 報告: ../doc/TDT-v6.0_E125_履歴長診断.md。図・CSV・凍結ソース・ZIP/SHA256も保存。ZIPはCRCと全ファイルSHA256を検証済み。
- 最終精度の基準は引き続きE71。STE超え未達。新しい実験は別番号・事前固定から行い、完成済みE124/E125を再実行しない。

---

# 引き継ぎ状態（2026-09-24 UTC）

ユーザーの「e123の次から実験を進めてください」により、E124をこのセッションで実施した。過去文書の一時停止は過去の状態であり、現在の実験再開指示が優先する。

- E123: failed_short_replication。追加データ順1/2で指数0.5の精度は対照と同じ。長時間延長なし。
- E124: complete。E71/E122各3抽出×16層＝96単位、8448候補batch評価。プロセスexit0、独立集計監査とアーカイブCRC/SHA256検証済み。
- 親モデルは不変。validation/test/diagnostic holdout評価0、重み更新0。
- 提案batchのq順位相関はE71 0.2599、E122 0.2062。参考batchでは−0.0053、0.0351。guard通過後の参考batch悪化は4/7、8/11。少数固定モデル診断で、参考batchはtrainの一部。真の誤採択率・学習失速の原因確定・精度改善とは扱わない。
- モーメントは固定モデルで8訪問から再構成したもの。学習中の過去履歴は再現していない。2親間の行指数も違うため、行指数の因果比較ではない。
- 一次結果: results/e124-v60-20260924/summary.json と FINAL_STATUS.json。
- 実装/計画: diagnose_v60_e124.py、E124_LATE_QUALITY_PROTOCOL.md。集計: report_v60_e124.py、保存: package_v60_e124.py。
- 日本語報告: ../doc/TDT-v6.0_E124_後半候補品質診断.md。ZIPとSHA256もdocに保存。

次番号E125は未実施・未登録。E124は追加学習の成功候補を選ぶ実験ではない。次に進むなら、候補生成のbatch依存性を抑える案、または履歴長/統計再構成に対する診断の頑健性を検討し、既存E68/E70/E108〜E112等との重複を確認した上で条件・予算・採否を実行前に固定する。最終精度の推奨基準は引き続きE71、STE超えは未達。

再開前にpsとFINAL_STATUSを確認し、完成したE123/E124を再起動しない。GPU実験は一本。凍結sources・親checkpoint・確定結果を保持する。
