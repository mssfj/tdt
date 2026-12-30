# E184 preregistration
Base 07f0eeb4ad7ce6cae34b2ead64faa186109f3fb3 / E183-accept-20261231/DEBATE_E184.md

## 5. E184 統合事前実施計画
### 固定条件
新規初期seed184005～184012の8親、過去親digest照合。Same256-BClip境界64、Open128ゼロ物理辺×両符号（256有向遷移）、8受け手、層1/7/13巡回、E183 Base採択：P純正解増正、または純増0かつ平均margin改善正の候補を、純増降順→margin降順→ID昇順で1辺採択、適合なし無更新。直接反転・削除なし。受け手と現合法候補の抽出乱数は同親同attemptで共通、分岐後は状態依存。不足はE183 Open同様無更新ログ、補充は元の規則以外なし。CPU1スレッド、BP/STE/公式val/test/GPUなし。

2方式：
- Base16：従来全256有向得点の全体順位（同点ID順、物理辺重複除去）から上位16物理辺を通常forwardで実測し採択。
- Top8：同順位の先頭8物理辺だけを通常forwardで実測採択。受け手別の割当なし・追加8の実測や仮採択情報を渡さない。両者で候補生成・代理得点・採択規則は同じ。
専用テストを明示パス/ファイル指定で本体前に実行（E183の同名import誤り対策）。同一状態・同標本・候補のTopo8がBase16先頭8と完全一致、実測8/16計数、無更新・tie・B隔離/合法性、状態復元テスト必須。

### データ・計時・監査
8親に各層化B1024、計8192枚を元ID・生画像非重複で予約し、全方式/全親の全更新から全BのIDおよび重複生画像を除外する。残り最大41,808枚固定乱数順、親間共有可、親内非復元巡回して尽きたら事前固定次順。方式間同じ順序。過去監査・選定との重複と巡回数・役割別延べ枚数・固有数記録。今回のBは内部隔離であって過去から完全未使用ではない。

各方式22秒×8親=352秒。単一ホスト/CPUスレッド、暖機は別状態から復元、固定乱数実行順回転。前処理・候補生成・代理計算・順位・通常forward・採択・更新・軽量必須ログを計時、deadlineまでに完了した更新のみ実時間断面。最低192試行まで必要なら追加し22秒に算入しない。両方式とも実測候補のスコア・d/h/救済/margin、状態hash・候補・採択・無更新・時刻・負荷を同形式のメモリ記録。Base16の仮Top8採択や受け手/層別/時期別集計・書出しは22秒計測外（ただし600秒総計上内）。Base16後半8辺によるP純正解増の上積み、仮Top8で同じ辺採択した割合、拒否・純正解正/marginのみ、受け手偏りを記録。仮採択は各時点の局所比較で軌跡反実仮想ではない。

事前の独立ベンチは総600秒/最低試行/監査の予算成立を確認、1.25倍率未達だけで中止しない。352秒本体、残248秒で事前ベンチ・追加試行・監査・検算。共通B8192終端副監査を実施するかはベンチ時点で固定し、総予測550秒超なら省略（主ゲートの専用B監査は必須）、600秒超見込みならHOLD。途中親/方式/時間変更禁止。全軌跡/監査対象/B番号SHA凍結commit後に通常forwardでB初評価。各親専用B1024を0/10/22秒、96/192attempt、各親10秒/22秒内両方式の最小採択数に揃えた断面（実行時間/標本も）で監査。等採択数0なら診断不能。共通B8192副監査を実施する場合は初期と22秒終端のみ全8親で算出し親平均差・8親勝敗を報告、同じ画像の相関を留保し主ゲートには用いない。

### 事前ゲート
G0：事前専用テスト合格・全16本22秒+最低192試行、合法性・再生・完全実験内B隔離・凍結・600秒。未達HOLD。
G1 主精度：22秒専用B1024×8のTop8純増合計>0、Base16比合計+24件以上（8192に対し約0.293ポイント）、6/8親非劣、勝>敗、最大正寄与一親除外後も差>0。未達G1 STOP。
G2 計算効率：22秒完了試行数合計比>=1.25、192試行B純増合計がBase16の90%以上。Base16純増非正なら品質比判定不能。倍率/品質比を個別報告。未達効率STOP、G1と分離。
G3 継続性：10→22秒のB純増合計が正、6/8親以上後退なしを両方式別判定。96→192試行も同条件で副判定。合法辺不足は別ログ。
G4診断：後半8採択や正解増上積み、受け手別集中度、P正解正採択率、純増ゼロmargin、B救済・初期正解喪失・観測再悪化・CE/平均margin・非ゼロ純増・100辺当たり利得（分母0なら未定義）、等試行/採択診断、巡回と速度。主ゲートを事後に救済しない。22秒は初期反復延長で中後期・収束・GPU効果を証明しない。
結果・事前プロトコル・コード・本体前専用テスト証拠・全必要ログ・freeze SHA・再現方法を専用フォルダへ保存。E184は事前計画。


## Implementation lock
Use E183 RNG conventions with prefix 184. Alternate method order with seeded start. Test by explicit path before benchmarking. Warm seed 5000 separately for three trials per mode and time six trials each from reset. Forecast = elapsed setup and bench + 8 times sum of max(22,192 times mean trial seconds) plus one trial per run + 100 s for overhead including audit. Common audit iff estimate <=550. HOLD above 600. Budget covers setup, bench, training, verification, audit and aggregation. No network, documentation or waiting time charged. Match at first completion of the minimum accepted count at each deadline. Count reharm on the shared schedule excluding matched-update cuts. Common B is concatenated in parent order and evaluated in batches of 256. Receiver concentration is measured by number of distinct receivers and largest share of submitted edges.
