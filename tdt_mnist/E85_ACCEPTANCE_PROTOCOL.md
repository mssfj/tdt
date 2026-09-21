E85 更新採用ルール比較（2026-09-21事前登録）
E84がSTE未達で終了した後、原初期化seed0各30秒。候補生成は従来MomentVectorEngineのRMS(beta1.9/beta2.99)、B128/radius.05、隣接nested32。ReLU/9×10/99954三値/16層/A8/固定scale、逆伝播/STE/潜在重みなし。
3条件: guarded対照は選択batchで最良候補を選び、別のguard batchでも損失差<0の場合のみ採用。selection_onlyは選択batchで損失差<0なら採用しguard計算を省略。pooledは選択損失差<0かつ選択差+guard差<0なら採用（同じBなので合計は両batch平均差の2倍）。validationは採否に使わない。いずれもstayを候補に含み、厳密な損失改善を要求する範囲を明記する。探索の自由度と選択batchへの過適合の両面を検証する。
全条件で毎step同じ3B非重複学習例を抽出。selection_onlyも乱数消費を揃えるがguard forwardは実施しない。その時間差を含め30秒比較する。guard evaluatorは共通の数値監査用に初期構築する。CPUで採用ルールの負/正/ゼロ/境界を検証。GPUは既存E77全16層感度/共有pool/一次二次統計/合法性/FP32 evaluator監査後reset。
5秒間隔のCE最小checkpoint（初期含む）。候補が対照+0.30pp以上かつ低CEなら最小CEを選び、追加初期化seed1/2各30秒で両方高精度/低CEを要求。準備/監査別記、学習時計は提案/選択/必要なguard/validation/保存込み。未達なら長時間なし。test0。
