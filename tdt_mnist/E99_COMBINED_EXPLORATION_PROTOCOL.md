E99 候補多様化×確率的guardの組合せ（2026-09-21事前登録）
E95 failed_resamplingとE98 failed_short_screenの判定は維持。後期探索の提案と採否を同時変更して相補効果が出るかを別実験で確認。共通E71 seed0 best（97.64%/CE.07637000694274902、親学習3765.13秒）から統計reset、各30秒。ReLU/9×10/99954三値/16層/A8/固定scale/B8192/radius.01/nested32、逆伝播/STE/潜在連続重みなし、test0。独立モデルseedではなくデータ順比較。
4条件: rms(順位雑音0/guard温度0)、diverse(.25/0)、soft_guard(0/.0001)、combined(.25/.0001)。順位雑音はE95の上位256内Gumbel、採否はE98の独立guard差delta<0必ず採用、delta>=0はexp(-delta/T)確率採用。全条件同数の提案/採否乱数を消費、data/proposal/acceptance RNGを分離。validation/CEモデル選択は通常CEのまま。単独成分の条件も同時再測定して組合せの優位を確認する。
既存CPU候補多様化12ケース・採否3108ケース合格を必須とする。実親/B8192で全16層感度/共有pool/統計/合法性/通常FP32損失に加え候補のNumPy順位一致を監査後reset。準備/監査別記、依存ソース凍結。
5秒間隔validation CE最小checkpoint（親含む）。combinedだけを選択対象とし、rmsより高精度/低CE、親+0.04pp以上/低CE、かつdiverse/soft_guardの各々より精度が低くなくCEが高くないことを要求。未達なら長時間なし。合格時のみ同一親の追加データ順1/2でrms対combined各30秒、双方高精度/低CEかつ親精度以上を必要とする。これは組合せの対照に対する再現で、相互作用の独立モデルseed再現ではない。合格だけで最終学習則採択としない。
