# TDT-v8 E197 研究討議議事録 — mssfj

2027-01-02 JST。E194 の独立検算確定後の討議。**E197 は教師分布の妥当性を診断する CPU-only 検証に限定する案。未実施・実行の追加承認待ち。新しい学習則の採択、新規訓練、GPU レンタルは行わない。**

## 資料・問題設定

3モデルへ同じ研究要約を渡した（過去の成功・停止判定・条件・限界、確定した E194/E195/E196、先行研究 Dust）。目的は潜在連続重み・BP/STE なしの三値学習で、MNIST の BP+STE を上回った後、一般スカラー損失・LLM の次トークン CE へ拡張すること。MNIST 固有の学習信号を避け、重複実験を事前に点検する。

- [E159 までの技術報告](../doc/tdt-v6-paper/technical_report_ja_E159.md)、[E194 改訂事前討議](../E193/DEBATE_E194_REVISED.md)：E48、E71、E85/E108、E126/E127、E143–144、E149–159、E188–193等の条件・失敗を含む。E71 の全辺順位は出力ニューロン座標摂動の対称有限差分×入力の因子化（辺ごとの full forward ではない）、一次・二次 EMA、隣接遷移、独立選抜と guard、30/900 秒の B128→512→8192 reset。E71 旧 CE-best 97.64%、対応 STE 98.10%、時計 3765/15.65 秒。独立 guard、遅い再順位、履歴・分割切替、複数辺相互作用の重複に注意。
- [E194 確定結果](results/run-69477889/README.md) (e2aecb2886a9715f88f309876dfb90fceef550dd)：F（忠実旧E71）97.306% / CE .09242、S（E193）91.805%/.29132、C（Sの採否のみCE）92.635%/.29480、P（BP+STE）98.421%/.07086。F/S/C各3600秒、P平均31.72秒、3 seed、同一D2。F全3 seedでS/Cを上回る。F/Sの差+5.501pp、F/Pの差−1.115pp。Fの実測ピークPyTorch割当486.8–553.9 MB、P159.8–227 MB、Fの重み＋履歴テンソル状態899650 byte、S100018 byte。Pの保存最終三値重みbyteは全訓練状態でない。メモリ優位は未実証。
- E194固定監査で等評価回数 nested vs 6単辺が首位（CE改善/秒差+.025091）、同じF900秒前の親からB256/600秒分岐では単辺6本 LのQbranch CE=.14464、nested R=.18516、L−R=−.040515、0/3、**STOP**。原因として overshoot を特定したわけではない。全辺供給・因子化順位・履歴・バッチ・数値経路（初期logit最大差.03220）等は交絡し、F優位をnested単独に帰属できない。公式val/test封印、490341試行の記録・状態、360対監査の算術、CPU評価を独立検算（全GPU感度/勾配を再計算したわけではない）。
- [E195-A](../E195-A/README.md)、[E195-B2](../E195-B2/README.md)：成熟状態で近接目標の射影stay、A oracleはQ悪化15/36。B1 640巡、B2 800巡でC1更新ゼロ、B2通常480巡にA改善候補が存在、Rmax<1。低ρでTが動いても射影stay。exact local optimality の証明ではない。LVHは既存有限応答と重複、DIC特殊教師・BP様、撤回。
- [E196-A](../E196-A/README.md)：32 seed、8→8→8→8、三値A8。前段等時間＋共通128試行読出し。Q回帰MSE/次token CE：P 2.11131/2.04733、M 1.74469/2.05916、I 2.70142/2.06024、Iextra 2.62319/2.05839、N 2.00482/2.04905、F 1.62746/2.03950。教師置換対照あり。P/M Gate A STOP、F非劣・CE 1%未達。回帰改善をCE/LLMへ外挿不可。
- Dust（https://qlabs.sh/research/dust/）：連続モデル37.7M、node perturbation＋外積、1M token CE5.934 vs BP5.959、20M token 4.802 vs BP4.633、4.431は外挿。等時間、三値、有利性は未証明。

## 実モデル・手順

- GPT-6.3 Astra、OpenAI API Playground、Standard/Medium、Store logs/ツール OFF。R1独立52秒＋896ms、2317 tokens、R2相互批評27.2秒＋502ms、1343 tokens、R3反論修正15.9秒＋307ms、787 tokens。R3は環境更新により元chatが消失したため、実取得した自身R1/R2・Carbon最終回答の要旨を新規同一モデルchatへ再提示した。
- Gemini 4 Carbon、Google AI Studio、Medium、一時chat・ツール OFF。R1独立約5m40s、4741 total tokens。R2実送信後はstreaming確認だが300秒ブラウザタイムアウトと環境再接続で一時chatが消失、**R2最終本文未取得**。1回のみ新規一時chatで独立R1とAstraのR1/R2批評を再提示して combined R2/R3 最終回答を取得（約50秒、2633 total tokens）。失われた回答を推測・代筆しない。
- Claude Opus 5.6、OpenRouter Medium、当該chat/modelのみZDR OFF、Web FetchのみON、研究要約及び公開GitHub raw 5URL（E159、E193改訂議事録、E194確定README、E195-B2、E196-A）の直接読取を依頼。provider の安全分類器が実リクエストを明示的に拒否（1.1秒、$0.016044）。取得・提案なし。FetchをOFFに戻し、拒否回避・再試行・別モデル代替なし。**Opusは議論に参加できていないため、以下はAstra/Carbonの2モデル合意である。**

## R1: 独立分析と提案

**Astra**：E196の教師条件エントロピーと周辺エントロピー、相互情報、モデルの期待soft CEを測る。凍結表現Zで H(Y|Z) が母集団で識別できれば、情報損失と読み出しの残余ギャップを分ける。ただし一意コードの経験分布を母集団扱いしない。読み出しクラス限界と最適化不良は別。F比較、CPU8 core-hours/8 GiB、学習なし。1%改善ヘッドルーム、1%教師情報、条件付情報損失割合50%/20%の暫定ゲート。これはE196後のD1案の具体化であり新規学習則ではない。

**Carbon**：E196教師のBayes floorを調べ、別途E194成熟F親を用いる固定候補診断（同一6候補+stay、単辺/入れ子/曲率を使う同ニューロン相殺ペア/2層接続ペア）を提案。曲率の近似を全辺因子化応答に追加し、他の評価でD2/Qの総CE・害率を比較する。候補供給と採否の分離を重視。初回提案の .10-nat CE(I) excess基準、過剰な因果推論、費用見積、全1/2辺探索の永久STOP案は未検証であり、後述の批評で撤回。

## R2: 相互共有・批評

**Astra → Carbon**：CE(I)−H(Y|X)はIの平均KLであって予測可能情報 I(X;Y) ではない。C_swapの局所二次項には実スケール・合法符号・量子化の段差/飽和が効く。clipped有限差分は古典微分ではない。C_pathの周辺 |g| 和は真の相互作用を測らない。E149–153との候補生成・推定・採否の差分を確認すべき。exact J_ij=L(w+δ_i+δ_j)−L(w+δ_i)−L(w+δ_j)+L(w) と探索予算を分離せずに因果主張不可。E195射影stayはexact local optimumではなく、E194分岐敗北はovershootの証明でない。D2/Qは既使用、固定一手勝利から長期優位を推定不可、3seedから全手法永久排除不可。FのEMA/独立S/G/スケジュールを揃える。費用/メモリ見積は実測前提。自身の案もE196教師の妥当性だけに縮小し4 core-hours/4 GiB。最大の自己批判：E196説明はMNISTのF plateauに直接効くとは限らず、Bayes headroomは三値表現で到達可能とは限らない。

**Carbon R2実応答**は一時chat消失で最終未取得。下記最終回答に批評・反論・修正をまとめて回収した。

## R3: 反論・修正

**Carbon（復旧combined R2/R3）**：同ニューロンペア/2層ペアPart B、overhead見積、因果断定、永久STOP、I excess .10基準を撤回。Astraの診断に同意。母集団条件entropyの推定にsingleton/collision biasがあるため表現群分けを外す。FのBayes headroomが大きくても三値可到達性を保証しない。教師情報>0.10 nats（約周辺entropy5%）とF excess>.02 natsを実用上の選別基準にする提案。正確な生成分布を復元し、有限support≤65536なら重み付き全数、その他65536 fresh iid contextを提案。実質4 core-hours/4 GiB cap、32seed、P/M/I/Iextra/N/F、学習なし。回帰雑音床は副指標。

**Astra（最終）**：Carbonのより厳しい情報基準を今後の投資判断の経験的基準として採用し、Bayes最良に対する1%改善可能性の数学的必要条件と分離する。16-step sequenceは前2tokenの文脈確率を実生成過程から伝播し、初期化・位置加重を含めるべきで一様文脈全数は不適切。MCは独立した完全sequenceを発生させ、依存するtokenを独立反復扱いしない。回帰教師がX条件で決定的なら雑音床0、遅延がない場合のみ副診断。F頭打ちの機構は未解決。

## 合意したE197案（実行未承認）

**E197 = E196-A teacher/checkpoint validity audit**。既存32 confirm seedsの凍結P/M/I/Iextra/N/F各arm、同じ教師とデータ生成分布、同じA8モデルの評価。元のQスコアを再現する妥当性チェック後、評価だけ。新しい学習、候補探索、読み出し再適合、checkpoint選択、表現grouping、公式MNIST val/test利用、GPUは禁止。E196 のP/M STOPは変更しない。

1. exact teacher conditional p_T(y|X)、入力の分布と初期化、sequence長・位置の重みを原本/コードから検証し、同一分布で凍結モデルの出力を復元。再構築不一致はSTOP。
2. 実生成過程の有限supportが≤65536で厳密な確率列挙が実行可能なら、前2 tokenの文脈分布を位置別Markov伝播し正しい重み付き期待値を計算（決して全数一様分布を仮定しない）。不可能ならseed固定かつ既存train/Qとは別RNGの独立完全16-step sequencesから1 seed当たり65536 context positions（4096 ×16、ただし元の評価対象位置を保つ）を生成。全arm同一。元生成器と同じ X・Y の意味を使う。MC誤差はsequence単位で評価。
3. 各seedに対し周辺H(Y)、L*=H(Y|X)、J=I(X;Y)=H(Y)−L*、各凍結armの期待 soft CE L_a=E_X CE(p_T(.|X),p_a(.|X))、excess L_a−L*、F比とsignal recovery（J>0のとき）を集計。元Qのhard CEとは区別。計算誤差、単位nat、対応seedを明記。MCのsampling uncertaintyと32seedのばらつきを分離、paired seed-level 95% interval（方法・seed・回数は解析前に固定）。exactならcontext MC誤差なし。
4. 回帰の同じ生成器を確かめ、決定的教師ならE[Var(Y|X)]=0。主判定を遅らせない範囲で報告。
5. 事前凍結の診断ゲート（seed対応の95% CI、以下は別々に報告）：
   - **Gate A 数学的必要条件**: D=(L_F−L*)−0.01 L_F。UCB(D)<0なら同じXでの unrestricted Bayes-optimal predictorでさえ F の1%相対CE改善が不可能（推定不確実性の範囲）。LCB(D)>0でも三値で可能とはいえない。
   - **Gate B 実用上の研究選別**: B1=(L_F−L*)−0.02 nat、B2=J−0.10 nat。いずれかのUCB<0なら当benchmarkを次の学習則選別から外す。両方のLCB>0かつGate AのLCB>0なら将来検討候補として残す。その他はINCONCLUSIVE。等号も未確定扱い。Astra初案のJ−0.01H(Y)は参考値として同時に報告し、判定には追加しない。Bは保守的な研究上の便宜的基準であり、統計的SNRや三値最適到達可能性の証明ではない。
6. **hard cap ≤4 CPU core-hours、≤4 GiB peak RAM、0 GPU**。計算開始前に入力/teacher/forward実行費・実測RSSと見積の事前計測を記録。cap内に忠実な再構築・評価ができなければSTOP（不完全箇所と理由を報告、他分布へ置換しない）。全データ、条件、解析コード、結果とCIをGitHubへ記録・照合。PASSでも追加実験や学習を自動開始しない。

### 対立点と未解決

- Astra初案1%教師情報説とCarbon .10nat基準は妥当性の証明ではなく選別強度の違い。最終AstraはCarbonのB基準に合意し、数学的Gate Aを別記することにした。
- E196の教師auditの結果で得られるのは当ミニ合成課題における予測可能情報と理論上のheadroomのみ。MNISTのF plateauやE194 frozen/live 逆転、BP+STEとの差、LLM転用を説明・証明しない。次のF機構診断は研究課題として残す。相殺/相互作用は仮説として保持、E149–153との厳密な差分・実費・新独立確認が必要。E194が示した固定監査と継続学習の食い違いを重視。
- **Opusは参加しておらず、3モデル合意ではない。** 新規実験の開始はmssfjの承認を待つ。
