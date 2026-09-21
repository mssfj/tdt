E121 共通途中状態での出力行スコア正規化（2026-09-21事前登録）
E120 passed_short_replication後、seed0/1/2のp1 last.pt（CE最良ではなく30秒終端）を各seed両条件共通の親とする。E121_PARENTS.jsonにSHA256を凍結。感度・選択・guardすべてB512、radius.05、統計reset。対照rmsは行正規化なし、p1は候補RMSスコアを各出力行RMSで割る（下限1e-8）。各追加30秒、親学習時間別記、全演算・評価保存時間計上、準備/監査別記。
ReLU/9×10/99954三値/16層/A8/固定scale/nested32、逆伝播・STE・潜在連続重みなし。感度・採否・validationは通常CE。各step1536件非復元抽出を3役割512件ずつに分離、データ順1215000+seed。全16層scalar/vector感度・共有pool・統計・行正規化・独立合法候補列挙・FP32評価監査後reset。ソース凍結、test0。
validation5秒ごとCE最小checkpoint（親含む）。全3seedでp1が対照より高精度かつ低CE、平均精度差+0.10pp以上で途中継続効果を確認。未達なら途中効果の採用を見送る。短時間改善を最終精度・STE超えと同一視しない。長時間確認は別途方式・停止条件を凍結する。
