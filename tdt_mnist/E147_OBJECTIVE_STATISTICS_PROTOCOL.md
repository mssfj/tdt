# E147 提案目的と統計再推定の2×2比較（結果取得前固定）
2026-09-26 ユーザー承認した提案を実行。
元E132/E133 moment_control last 3親、CE/sigmoid×carry/rebuildの4条件各90秒。主時計は再推定を含む。元モデル/scaleは全条件共通、再推定中に重みを変えない。
carryは親EMA/tそのまま。rebuildは同じ固定親で、再推定rng1477000+seedが作る16個の8192例batch（各batch内非重複、batch間重複可）について全16層の感度を各目的で計算。EMA first/secondをゼロからbeta .9/.99で16回更新、t=16としてbias correction。各目的同じbatch列。準備だけでなく感度計算/gradient保存/統計保存を90秒内に含める。学習をゼロ統計で始める単純resetとは異なるが、短い履歴に置換する効果も含む。
CUDA graph構築/初回数値監査/共通親検証は時計外で別記。再推定・開始checkpoint保存・学習提案/選択/採否/記録/検証は時計内。90秒を超える最初の試行境界で終了。固定16/32試行checkpointを副比較として保存、未到達は未到達と報告（隠れた時計外延長をしない）。
共通：CE/sigmoid有限差分感度RMS、P8192、radius.01、nested k0/1/2/4/8/16/32。S8192精度選択、guard全train50000の精度厳密改善、CE veto/分割条件なし。抽出1475000+seed、方向1476000+seed。再推定は学習rngを消費しない。検証を再推定/採否に使わない。test/diagnostic未使用。
主採用候補基準：費用込み90秒の終端検証精度が対CE-carry平均+.04pp以上・全seed非悪化・親平均非悪化、主256/別8192双方で成立。最終採用/長期開始はしない。固定16/32試行・CE-best・2×2差の差は副比較。差の差=(sigmoid rebuild−carry)−(CE rebuild−carry)。再推定に特有の目的変更効果か、一般の履歴置換効果かを切り分ける記述比較。統計分散/履歴長まで完全に分離するものではない。16回を結果後に調整しない。
監査：NumPy目的式、CE旧engine同値、全層graph/eager、親統計復元、再推定の全256gradient保存・CPU EMA/t再構成・同batch再生成・重み不変、全checkpointコード/EMA/目的ラベル、CPU候補/採否、初回例別集計、終端再測定、全選択train両形状/全採択検証両形状/望遠和、ソース入力hash、ZIP CRC/SHA。失敗自動再試行なし、安全上限3600秒、完了まで追跡して報告。
