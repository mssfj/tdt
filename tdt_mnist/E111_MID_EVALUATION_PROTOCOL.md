E111 共通途中状態での評価バッチ拡大（2026-09-21事前登録）
E110 passed_short_replicationを確認後実施。E110 both512の各seed0/1/2 last.pt（bestではなく約30秒終端）を両条件の共通親、SHA256と親学習秒を記録。感度B512/radius.05、RMS統計reset、ReLU/9×10/99954三値/16層/A8/固定scale、nested32、逆伝播/STE/潜在連続重みなし。
各seed追加各30秒、rmsは選択512/独立guard512、both2048は選択2048/独立guard2048。全方式同step4608件非復元抽出、proposal先頭512、選択512:2560の先頭eb、guard2560:4608の先頭eb。データ順1115000+seed。全追加forward時間/work計上。全16層感度および実batchの選択7/guard2候補を独立通常full forwardと1e-6未満で監査後reset。準備監査別記、ソース凍結。
5秒間隔CE最小checkpoint（親含む）。全3seedでboth2048が対照より高精度かつ低CE、平均精度差+0.10pp以上なら次段階。未達なら途中拡大を採用せず、E110初期効果と区別する。長時間最終確認は方式・停止条件・seedを別途凍結して実行。test0、短時間改善はSTE超えの証明ではない。
