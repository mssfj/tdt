# E135：候補分解・多様化と精度採否安定化の分離短時間比較
2026-09-25実行前固定。ユーザーの精度主基準を優先。E134から感度方式の終端seed0/1/2と保存統計を共通親として再利用する。独立した3初期化に由来する親だが、既に探索に利用済みであり確認専用の未使用seedではない。

## 5条件×3親×30秒
- control：通常nested k0/1/2/4/8/16/32、Sの最小CEを選びGでも厳密CE改善なら採択。
- singles：通常7候補にRMS順位2〜7の単独変更6候補を追加（計13）、CE-S/Gは共通。
- diversity：通常7候補にRMS順位33〜64のnested k1/2/4/8/16/32を追加（計13）、CE-S/Gは共通。
- accuracy：通常7候補、Sの誤分類数最小（同点はstay/候補順優先）、Sで厳密改善した非stayについてGでも誤分類数が厳密に減れば採択。CEは拒否条件にしない。
- accuracy_consensus：通常7候補、S1/S2双方で誤分類数非増加かつ合計で厳密減少する候補から合計誤分類数最小（同点は候補順）を選ぶ。G1/G2双方で非増加かつ合計で厳密減少なら採択。CE条件なし。これは方向一致の経験的安定化で、統計的有意性の保証ではない。

候補生成の効果はsingles/diversity対control。安定化の効果はaccuracy_consensus対accuracyを直接比較し、両者対controlも示す。候補拡張と精度採否を組み合わせない。singlesとdiversityの候補数は同じ。

## 共通条件・費用
各seedで対応親のコード・固定scale・全16層first/second/tを完全復元。B8192/radius.01/RMS .9/.99、ReLU/A8、三値隣接変更、16層循環をlayer0から再開始。保存親のRNG/層位置の完全継続ではなく対応続行比較。各run独立データ乱数1355000+seedで、全条件共通の非重複P/S1/G1/S2/G2各8192例を抽出。未使用batchも抽出して乱数列を揃える。同stepまでは共通batch、時間内更新数は方式間で異なる。
採否評価は全条件とも通常FP32 chunk256、端数なし、例別CEはFP64集計、誤分類数は整数。E134の評価形状感度を踏まえ統一するため、旧8192一括CE対照の速度・結果を再現する比較ではない。候補感度のP計算は元の8192。候補生成・CPU独立順位確認・全S/G計算・ログ/validation/checkpointを30秒時計内。追加計算を無償にしない。準備/初回監査は別計上。
各runを固定30秒後のstep境界で停止。validationは10秒間隔と固定step16時点・終端。step16未到達は欠測、延長なし。固定step16は全層1巡の副比較。CE-bestは補助保存、終端精度と混ぜない。親を含む最大精度checkpointで採用判定しない。実行順はseed0でcontrol/singles/diversity/accuracy/consensus、seed1で逆順、seed2でaccuracy/consensus/control/singles/diversity。seedを結果で省略しない。

## 精度判定と範囲
主：30秒終端validation精度の対応差。各方式対controlの3seed平均+.04pp以上、全seed非悪化、かつ親に対する平均差非負なら次の確認候補。accuracy_consensusはaccuracyとの差も同じ規則で別判定。CE改善は要件にしない。固定step16精度・終端CE・CE-best精度/CE・採択数・更新数・処理step数・準備時間を併記。終端のvalidationをchunk8192でも再測定し形状ごとの同基準判定を併記、主結果を後から置換しない。主/別形状で判定不一致なら数値感度ありとして確認候補を保留。形状確認費用は時計外の診断費用として計上。
短時間・利用済み親であり、長期最終精度の採用確定ではない。全15runで停止。test/diagnostic holdout利用0、新しい長期実験や方式合成を自動開始しない。

## 監査・保存
E134入力hashおよび元E132/E133保存値を照合。ソース/親を凍結。同一感度核の既存数値監査を参照し、全3親全16層でgraph/eager・統計復元・EMA更新を再確認して復元し直す。候補は各stepでCPU独立順位列挙一致、全モデル合法/固定scale。採否規則はsynthetic CPU独立列挙監査。全S/G評価の先頭chunk graph/eager厳密一致。初回stepの例別損失/予測・全step勾配/score・選択/guard値・実変更座標を保存。最後に全checkpointを全stepから再構成、t/EMA推移・採否・CSV CE-best・初回例別評価・全終端再評価を監査し報告/ZIP/SHA256。失敗時停止し条件を結果で変更しない。
