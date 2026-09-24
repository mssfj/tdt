# E127：全train適合とguard採否の切り分け（2026-09-24 UTC）

ユーザーが依頼した①現時点の適合不足/汎化差、②全train目的に対する採否誤りを診断する。新規学習・候補則変更・test評価なし。E126の続行学習はしない。

## ① 保存モデルの適合
同じseed0のSTE E24-fixed best、E71 best/last、E122 best/last、E126のrms/exact_same/exact_independent各last（計8モデル）を固定。SHA256を実行前に保存。E126 bestは全方式でE71 bestなので重複評価不要。STEは既存ZIPから該当2ファイルだけ復元し、既存restored_ste_reference.jsonのSHA256と照合する。

全train50,000例と既存validation5,000例で通常FP32 ReLUモデルのCE、精度、誤分類数を再測定。入力9×10・分割seed5900・A8・99954コード・固定scale一致。評価は既存evaluate_activationと同じ256例chunk、端数は実際のサイズで評価する。FP32例別CEをFP64で集計するため既存FP32 batch和との差は1e-6以内を照合。保存validation値と精度一致/CE差1e-6未満を確認する。

主にE126 last−親E71 bestのtrain/validation CE差と誤分類数差を示す。両CEが減る、trainのみ減る、両方増える等を区別する。精度とCEが異なる方向に動く場合もそのまま報告する。STE比較は表現条件を揃えた記述で、単一seedから一般的原因・有意差を主張しない。

## ② guardに渡った候補の全件再評価
E126 exact_same/exact_independentの各111stepを親から再構成し、Sが選んだ非ゼロ候補のみ全train評価する。対象は36+38=74件、採択9+7=16件、棄却27+31=58件。各候補は実軌跡の変更直前状態に対する反実仮想。棄却候補は実軌跡へ反映しない。採択のみ記録通り反映し、終端がlastと完全一致することを確認する。

判定基準は全trainのCE差D=CE(candidate)−CE(before)。D<−1e-7を改善、D>1e-7を悪化、その間は数値近傍。guard採択かつD>1e-7を全train基準の悪化採択、棄却かつD<−1e-7を改善候補の棄却と記録する。分母（採択/棄却件数）を必ず示す。真の母集団や未知testに対する誤採否率ではない。全trainはP/R/S/Gを含むため、独立汎化評価ではない。

S/Gのbatchは既存data RNG1265000をstepごとに4×8192非復元抽出して再現し、保存CEと通常FP32再評価の差<1e-6、argmin/guard符号一致を確認する。主判定の例別損失は256例chunkから得る。同じ全train候補・beforeを8192例chunk（端数実サイズ）でも評価し、分類が変わった候補はshape_sensitiveとして別記し、頑健な採否件数から除外する。数値監査の結果に合わせ閾値を変更しない。

採択候補の全train CE差を合計すると終端−親に一致することを1e-10以内で検証する。train正解化/誤分類化の件数も保存する。最初の採択候補・最初の棄却候補だけ、主256chunk全件を独立eagerで再計算しgraphとの差<1e-6、予測一致を確認する。全候補で先頭chunkのgraph/eagerが厳密一致することも確認。

rms対照は保存stepに更新座標がないため②の再構成対象外（①終端比較には含む）。Sでstayとなったstep、選ばれなかった入れ子候補、shortlist外は対象外であり、探索全体の改善候補総数やselectionの見落とし率は推定しない。

## 停止・保存
GPU一本。8終端比較と74候補の全件で終了し、結果を見て候補やモデルを追加しない。データ準備後1800秒を超えたら未完記録で停止する。全trainは経験目的の診断にのみ使用し、新たな学習/モデル選択はしない。validationは8保存モデルの確認のみ、test/diagnostic holdout評価0。

ソース・参照ファイルSHA256・実行環境・例別train損失/予測・候補ごとの全train差/採否/S/G再評価・独立監査・集計・報告・ZIP/SHA256を保存する。E126以前の一次結果を変更しない。
