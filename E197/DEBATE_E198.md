# TDT-v8 E198 研究討議議事録 — mssfj

2027-01-02 JST。E197確定後の検討。**E198案はE194の既存凍結監査における数値経路の採否差（guardのみ）を検証するCPU診断。未実施、追加承認待ち。** 学習則の改善やFの長期頭打ちの原因を確立する実験ではない。

## 共通資料

[Astra・Carbon・Opusを招集したE197計画](../E194/DEBATE_E197.md)、[E197確定結果](README.md) (f4304e1f8f5e7d3e723197d85304a36918dbe4f5)、[E194確定結果](../E194/results/run-69477889/README.md)、[E194 PREREG](../E194/PREREG.md)、[E159技術報告](../doc/tdt-v6-paper/technical_report_ja_E159.md)、[E194改訂討議: 歴史比較](../E193/DEBATE_E194_REVISED.md)、[E195-B2](../E195-B2/README.md)、[E196-A](../E196-A/README.md) を根拠とする。

同じ過去実験要約を両実モデルへ送付。TDTの目的はnative ternary・A8を基本にBP+STE/潜在連続重みを使わない学習則を構築し、MNISTでBP+STEを上回った後に一般損失/LLMへ拡張すること。MNIST特有の学習信号は避ける。E48/E71の独立CE・候補/履歴、E85/E108/E126/E127/E143-144の既存guard/rerank、E149-153の相互作用/曲率、E155-159の切替・履歴、E160経路、E175-193の有限応答/短期と長期差、E195射影の凍結、E196の局所頭・Gram STOP、Dust連続モデルとの相違を共有した。

- E194: F=旧E71移植 97.306%/CE .09242、S=E193 91.805%/.29132、C=CE採否 92.635%/.29480、P=BP+STE 98.421%/.07086。F/S/C各3600s、P平均31.72s。Fは1800秒97.233%→3600秒97.306%で平均+.073pp。Fの割当ピーク486.8–553.9MB vs P159.8–227MB。F状態899650byte incl EMA vs S100018、P保存重みは訓練全状態ではない。メモリ優位未実証。固定監査等評価回数nestedの利点+.025091 CE gain/sec (3/3) は600s分岐で反転（L単辺6 CE .14464、R nested .18516、L−R−.040515、0/3 STOP）。overshoot因果未確立。
- E197: 32seed、64前2token文脈×16位置の実生成分布厳密伝播。H(Y)2.027096、H(Y|X)1.981527、I(X;Y)=.045569 CI[.039031,.052724]、F soft CE 2.043445、excess .061918。1%数学的改善余地と.02 excess gateは通過、情報量.10nat実用基準B2でSTOP（無情報・三値で改善不可能の証明ではない）。P/M/I/Iextra/N/Fのsoft CE全て理論上真の周辺定数予測H(Y)を下回れず、回収率負。回帰条件分散0。384既存スコア再現0差、独立検算max3.55e−13、8.49 CPU秒。E196-A P/M STOP維持。新しい学習則は確立していない。

## 実モデル・ラウンド

- Astra: OpenAI API Playground GPT-6.3 Astra Standard/Medium、Store logs/ツール OFF、R1 fresh independent chat 21.6s+337ms/764 tokens、R2 actual 13.5s+49ms/548 tokens。同じchatのR3開始時に接続切断、再接続過程でエージェントの入力が安全判定により拒否され終了した。**Astra R3の実API最終本文は取得していない。** 再試行・言い換えによる回避なし。
- Carbon: Google AI Studio Gemini 4 Carbon Medium、一時chat・ツール OFF。R1 fresh 19:25開始、約1m40s、2791 total tokens、R2 actual 19:29開始、1m26s、累計4171 tokens。クラウド環境切断でR1/R2のchatが消失しR3未送信のため、実取得済みR1/R2とAstra批評・調停案を新しい同一モデル一時chatに再提示し一度だけR3を取得、41.8s、1872 total tokens。
- Opus 5.6はE197討議の実リクエストで安全分類器による拒否が確認されており、同研究依頼の再送や代替は行わない。
- **R1およびR2の相互独立・相互批評は両モデルで実施済み。Carbon R3は下記調停案に同意。Astra R2のguard-only案と整合するがAstra R3未取得のため、完全な3ラウンドの両者最終合意とはしない。**

## R1 独立提案

Astra: 新しい次token benchmarkに移るよりE194 Fの頭打ちを優先。Fの旧数値経路とordered A8の初期logit差 .03220 が更新候補選定の順序を変えた可能性を仮説とする。900/1800/3600秒の凍結親、同一候補・選択例・guard・予算・tie、F vs ordered A8 の選定を比較。独立CEで3seed改善、候補cluster CI、害のCEコスト25%低減を提案。数値差の存在は原因証明ではなく、CPU再現が必要。

Carbon: F plateauを優先。全16層の生存/飽和・Hamming、FとPの比較、層別32辺の順位とCE差、別のnode Rademacher摂動×前層活性の順位を提案。層割当と順位差のゲートを設定したが、既存round-robin、E71類似、因果不明、既使用D2、計算費見積の問題があった。

## R2 相互批評・修正

Astra → Carbon: Fはすでにi mod16で層巡回しておりglobal top32 starvationは層選択頻度の原因にならない。Hamming差は棄却か機会不足かを分けない。Rademacher node×activation はE71類似、同時node干渉や三値辺の正確な効果ではない。自案も初期最大logit差は成熟順位差や害を証明せず、CPU fallbackによるGPU arithmetic再現は未保証。固定評価の長期反転も考慮。**候補再生と記録一致を先にし、B勝者を固定してGだけ置換する診断**へ縮小。CPU120s上限を暫定提案、保存900pre親、同一512例独立train adjudication、3seed条件付き判定、害25%減、net gain/opportunity≥1e−4。

Carbon → Astra: R1の層quota/Hamming因果/Rademacher/既使用D2/45秒見積/全F族STOPを撤回。E194の数値経路を区別。BF16 integer-product/CPU FP32 fallbackはstable_suffixによる感度のみ、B/Gはold.model_forward F.linear FP32とCE FP32、TF32なし。候補を再生成せず保存候補を用い、CPUで実際のB/G記録を再現できることを確認するのが先。B/Gの2×2（両方歴史/ordered、Bだけ、Gだけ、両方）を提案、900CPU秒、3seed条件・害25%減、監査unit CI（擬似反復の問題あり）を提案。一手結果の自動昇格は禁止。

## R3 反論・調停

一次資料 [model.py](../E194/model.py) のchoose_rows、[legacy.py](../E194/legacy.py) のmodel_forward/stable_suffix、[mechanism.py](../E194/mechanism.py) を確認した。fixed auditはseed、親(F/S)、at、layer、factor、armごとにix/targets/changes/q/losses/ev/accept/ids hash/費用を保存。P/B/GはPCG64 token [194,1,seed,at,layer]、各256 disjoint。F親は900preと3600、layers 0/5/10/15。old.model_forward と共通ordered A8評価は同じ数学を意図していても積算・量子化経路が異なる。初期差 GPU .03220、CPU .027154 は警告であって後半異常の証明ではない。

Carbon最終はB/G factorialと監査unit CIを撤回、B勝者変更時のG記録不在・多重比較・3seed擬似反復を指摘し、以下のguard-only案へ同意。AstraはR2で同じguard-only機構を推薦していたが、R3最終応答なし（上記）。CPU120秒 vs900秒および3600主/900pre副条件は親の調停案＋Carbon確認、Astra最終確認は未取得である。

## E198 統合診断案（未実施、mssfj承認待ち）

### 一次診断

E194の既存凍結監査のF親だけ、3seed×2時点（900pre・3600）×4層（0,5,10,15）=24単位。各単位の既存 **equal_calls右側（nested）** の保存候補列を使用し、新規探索はしない。armが前のゲートで選ばれたという履歴は開示するが、E198では各seed/layerを結果により除外しない。候補勝者qを変更せず、**G採否の数値評価だけ**置換。B-only/B+Gは保留する。主対象3600秒12単位、900pre12単位は副記述（実学習のB8192とは違うB256固定監査であることを明示）。

### 事前に凍結するもの、再現ゲート

1. E194ソース・全24親・監査ログ・split SHAを元の独立検証済み原本から復元し、ソースとmanifest照合。記録のix/targets、合法ternary候補＋stay列を再構成、P/B/Gデータは保存tokenで復元、ID hash・全例・親状態を照合。**新たな感度・順位の再生成はしない。**
2. old.model_forward FP32/CE FP32で保存B全候補loss、q/tie、実際のguardの前後lossとaccept（stay/候補なしならskip）を再現。候補・方向・q・accept一致100%、ログとのloss最大絶対差≤1e−6。元のguardがない単位を総分母から恣意的に除外しない。共通ordered A8 の既存CPU parity fixturesもPASSを要求。どれか不一致/欠測・予算超過なら**STOP、歴史的GPU採否の推論はしない**。許容値事後変更なし。CPU/GPU演算差と歴史的誤更新を区別する。
3. 事前凍結した1組512 legacy train37712 IDを、全24単位のP/B/G IDの和集合と排他的に抽出。抽出RNG・ID/hashを登録前に固定（元E194 trainに既露出、**新規汎化holdoutではなく、今回の判断用と独立な既学習例**）。D2/Qaudit/Qbranch/Vsel/公式val/testは評価しない。
4. B勝者qは記録と同一、同じG例・同じstrict decrease・stay/同値・同数の候補比較条件で、old FP32 G（対照）とcommon ordered A8/double CE G（変更）を比較。後者はcorrected ordered評価器の定義通りで、精度やclassification marginは採否に使用しない。
5. 上記adjudicationの512例で共通ordered double CEにより親、子の差 d=CE(child)−CE(parent) を測る。stay/棄却は0。採用harm=max(d,0)、net=採用d。保存q=stayは両方0。全単位・seed別採用/棄却・disagreement率、net/harm、候補と評価calls、CPU費用、peak RSSを報告。

### 判定（事前登録、推測ではない）

3600秒主12単位、各seed4層平均、seed等重みの条件付き記述判定。A8側優位=net_historical−net_ordered（大きいほど良い）。全3seedでG採否不一致が1件以上、全3seedで平均優位>0、pooled mean≥1e−4 nat/opportunity、かつ歴史的pooled harm>0でordered pooled harm≥25%相対減をすべて満たせば **SUPPORT（静的guard差仮説のみ）**。それ以外はSTOPこのguard-only機構、全F族否定ではない。900preは記述のみ。3seedで層/単位を独立seedとするCIを作らず、過去の固定監査から新規軌跡の成功を主張しない。

### 資源と後続

**CPU hard cap ≤900 CPU秒（全復元・parity/評価/検算のCPU費用を記録、プラットフォーム転送時間は分離）、4GiB peak RAM、GPUなし、訓練なし、候補探索なし。** スコアを見る前に原本復元・登録・費用見積・小型/非科学fixtureで盲事前検証。cap超過を見込むなら進めない。事前登録・コード・hash台帳・各unit/seed結果・別算術検算・再現手順をGitHubに保存。SUPPORTでもF plateauの因果、長期学習改善、BP+STE優位、LLM転用の証明ではない。**自動でE199学習へ進まない。** 次の学習実験は追加承認が必要。

異なる数値経路の再現不能、現実の成熟親でguard差が十分見られない、既定効果下限未達の場合はSTOPであり、それ自体が研究結果。新benchmarkの構築は優先せず、Fの改善可能性・資源差の問題は引き続き未解決。
