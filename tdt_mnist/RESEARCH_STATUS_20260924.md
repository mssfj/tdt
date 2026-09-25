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
