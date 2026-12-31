# E188-D Astra × Carbon 討議議事録 (2026-12-31 JST 10:54–11:00)

## 討議の根拠と結論
- GPT-6.3 Astra (OpenAI Responses API, standard/medium) と Gemini 4 Carbon (Google AI Studio paid API, Medium) を実際に使用。各モデル4応答、計8応答。独立提案を先に両方取得し、互いの提案・批評を共有し、反論修正と最終合意確認を実施。本議事録は回答を日本語で要約したもの。
- [凍結ソース](https://github.com/mssfj/tdt/tree/98ea19179af4017c5a9ab8fcdac485e3baaa2ead/E188-convergence-20261231)、[実GPU証跡](https://github.com/mssfj/tdt/tree/219364408b502d0ab8fae3532bd59c701591194f/E188-convergence-20261231/results/g0-failed-69083948)、[E188前回討議](https://github.com/mssfj/tdt/blob/dev/E187-fixed30-20261231/DEBATE_E188.md)。
- CPU G0 16層×6遷移及び96 decision fixture合格。GPU（RTX5060Ti, driver 595.99.02, torch 2.10.0+cu130, NumPy 2.5.4）STE graph smoke PASS。TDT all6 初回 seed0 B256 layer0 v0 u2 -1→0で GPU内 full/reference と exact suffix/logit一致確認後、CPU oracle比較が246/2,560不一致、最大絶対差0.028553366661071777 (22,6)、最大相対差2.998074531555176 (46,3)、atol=rtol=2e-5。G1・本学習・公式testなし。GPU契約は削除済み。原因未確定、FP32演算順とA8境界増幅は仮説。
- **決議 D-CPUのみGO。D-GPU、新G0、G1、追加GPU契約はHOLD。旧E188をFAILのまま永久保存する。**

## R1 — 独立提案
**Astra:** GEMM/RMSの演算順差→A8半整数境界→後段増幅を第一仮説。版/環境差、初期値・scale・転送・共有実装差、GPU非決定性も検証。CPU再生、同一GPU fixture 3反復、全層中間値、共有入力・整数code固定で因果検証。旧G0維持、別IDの独立fixture、順位/採否/更新96/96、数値と学習則を分離。
**Carbon:** FP32縮約順・rsqrt差、環境差、TF32/決定論設定を仮説とし、まずCPU replay、次に最小GPU診断、FP64基準、A8 code反転で246出力要素を説明する方向。固定1e-5境界・最終2e-5と96/96一致を提案。ただしR1の境界式は整数への距離であり誤り、GPU内一致を「実装バグではない」とする過剰結論もR2・R3で撤回。

## R2 — 相互批評
**Astra → Carbon:** 半整数への距離は t = 実際の丸め前値として abs(abs(t-round(t))-0.5)。固定1e-5根拠なし。GPU内一致は共通実装欠陥を排除せず、logitのみでは初期状態差反証不可。FP64は歴史的FP32 oracleではない。246件は独立原因数ではない。双方向強制置換で差の消失/再現、後段二次分岐も検証。G1未観測でも改訂の選択バイアスあり。GPU-ref独立実装、候補集合・tie順・採否・更新codes・3反復完全一致が必要。
**Carbon → Astra:** 自案の過剰主張・非境界最終logit判定を撤回。Astra案の96件順位の比較相手曖昧、同一GPU独立参照が必須と指摘。GPU保存codeをCPU注入する方法を提案。seed0に過適合しない別IDのfixtureが必要。その時点では固定1e-5や介入下絶対差2e-5をまだ提案。

## R3 — 反論・修正
**Astra:** CPUへのcode注入だけではGPU側因果実証不能、scale差もあり、固定1e-5や絶対差2e-5は旧atol/rtolと別であるため再考。BClipはproxyでexact採否ではない。D-CPU後、承認済みD-GPUの3反復と共有入力・codeのみ/scaleのみ/共通qの双方向介入を要求。新G0は完全新seed/別B256、独立GPU-ref、BClip全物理edge順位・K4/K8 shortlist、exact(d,g,-id)、(d,g)>(0,0)採否・更新codesを比較、CEは使わない。機器間ゲート閾値未合意、G1禁止。
**Carbon:** 固定1e-5を撤回し半整数距離を訂正、scale/q介入も受容。GPU-refは全物理edgeのproxyとshortlistのexact評価という2段階を独立実装する、と明確化。D-CPU中間tensorを同梱するD-GPU単一ジョブで3反復・双方向介入を完結する案。機器間同等性は単層比較・境界外code一致・介入下一致を候補とし、τ_DはD実測後凍結。非介入CPU/GPU最終logitや採否差を旧基準のまま必須判定することには反対。

## R4 — 最終合意
**Astra:** 「最小合意案を承認する。E188-D CPU replayのみ実施合意成立。」A8境界説は未確定、固定閾値撤回、Carbonの2段階独立ref受容、96 transition と96 decisionを分離、D-GPU単一job・3反復・双方向介入は別承認。非介入差全件報告。τ_D・共通q介入許容・非介入差上限・新G0機器間ゲートは未合意。D-CPUのみGO。
**Carbon:** 「D-CPU先行および段階的検証枠組みに合意成立」「最小の合意案に完全合意」。Astraの3点に同意。境界閾値撤回、GPU原因未確定、GPUの双方向3因子介入、原因不明時HOLD（バグ断定なし）、2種類の96 fixture、独立ゲート。未合意の具体閾値・非介入差上限設定はD実測後かつ新ID独立fixture結果を見る前に凍結。D-GPUは別承認。CPU再生時は不一致標本一覧・半整数距離との対応表を作り、相関を因果とはしない。

## D-CPU（今回実行する具体最小作業）
1. 凍結E188のソースハッシュ、証跡アーカイブSHA256 29e8a631c018f7419caaad241997cb3a8bfc0176c0c5115d99cc22057f877ff5、各ファイルmanifestを照合。既存FAILの保存edge, cpu, recheck, deviceを読み取り専用で確認し、旧atol=rtol=2e-5違反数・最大差・不一致標本別の差と元IDを再集計。CPU proofの環境とGPUホストでのCPU環境および今回CPU環境を記録し、両バージョン比較が可能な範囲を正直に報告。
2. 凍結失敗fixture seed0、pilot先頭256、layer0 v0 u2 -1→0。標本ID、入力x、初期codes、固定scale、変更後codesのSHA256、保存cpu/recheck/今回CPU再生logitの一致を確認。旧コードを変更しない。旧証跡に未保存の入力hashは直接比較不能と明示。
3. 遷移前後の全256標本×全16線形層、各RMS前後・残差・linear出力・A8 scale, t, integer code, qをtrace。半整数距離 abs(abs(t-round(t))-0.5) を実際の演算順で収集、各標本最小値・座標と不一致標本の対応。固定閾値を原因判定に使わず、CPUで支持証拠のみ。3回再現のhashと環境差を記録。結果/中間tensor/manifest保存・照合。設定/証跡/再現不一致ならHOLD、GPU原因断定なし。
4. ここで停止。G1、本学習、公式test、新たなGPU租借、閾値・アルゴリズム変更は禁止。

## 後続（D-CPUの結果待ち）
D-GPUは別承認、同fixture 3反復を単一ジョブで共有入力・codeのみ/scaleのみ/共通qの双方向介入、初発浮動差・初発code差・二次分岐の計測。原因確定までHOLD。新IDの機器間数値/機能ゲート、τ_Dの根拠・単位、介入許容式、非介入順位/採否差の事前上限は未合意。新G0では完全新seed/訓練用別B256（val/official testなし）、16層×6遷移の96件と初期/編集/密×16層×K4/K8の96 decisionを分ける。2段階独立GPU参照（同候補集合、BClip全順位・tie候補順、K4/K8、shortlistだけのexact全forward、辞書式(d,g,-id)、(d,g)>(0,0)、更新codes）を設計。実データを観測する前に合意・凍結する。旧G0を遡及合格させない。
