# E136：候補数を増やさない順位外探索
2026-09-25、実行前固定。E135では候補追加により更新回数が減り、多様化の固定16step改善が時間終端で残らなかった。そこで候補数とk集合を共通化し順位区間だけを変える。過去結果の判定を変更しない。

## 条件
E134/E135と同じ感度方式の1時間終端seed0/1/2を共通親。各親のコード・固定scale・全16層first/second/tを復元する。E135の短期終端を親にしない。
3条件各60秒、3seed、全9run：
- control：RMS順位1〜32位からnested k0/1/2/4/8/16/32。
- window：RMS順位33〜64位から同じnested k集合。通常候補を追加せず置換。
- alternating：全層を1巡する16step周期で通常区間と順位外区間を交互に使う。step1〜16は通常、17〜32は順位外、33〜48は通常……。各層は両区間を交互に使う。
どの方式も候補は7、P8192による感度測定1回、S8192で7候補、非stayならG8192で2候補。全方式のCE-S/G・k集合・感度更新・採否chunk256を共通にする。順位外の負予測コスト不足は既存規則どおり非変更。非stay率に伴うguard費用の違いは実際の費用として記録。
RMS .9/.99/radius.01、ReLU/A8、隣接三値、固定scale、16層循環。実履歴継承でresetしない。乱数1365000+seedでP/S/G各8192を非重複抽出し同stepのbatchを条件間で揃える。保存親のRNG/層位置の完全継続ではない。seed0順control/window/alternating、seed1順window/alternating/control、seed2順alternating/control/window。
全stepの候補CPU列挙・感度/score保存・採否・validation/checkpoint等を時計内。データ/graph準備・最初の数値監査・最後の別形状検査は別費用。主予算60秒、step境界停止、延長なし。validation10秒間隔、step16/32、終端。CE-bestを補助保存。交互方式のstep16は対照と同じコード/統計になることを監査する。

## 判定
主：60秒終端validation精度。候補対controlの3seed平均+.04pp以上、全seed非悪化、親に対する平均差非負なら次の確認候補。CE改善は要件にしない。終端をchunk8192でも検査し、形状で判定が変わる場合は保留する。主/別形状両方の同基準を通過すること。固定step16/32、終端CE、CE-best精度/CE、steps/採択/変更数/評価例数/時間を併記。方式間で更新数を後から揃えて主判定を変えない。
利用済み3seed・後半短期の探索であり、長期採用や未知test優位を意味しない。全9runで終了し結果に応じて条件追加・長期自動開始なし。test/diagnostic holdoutなし。

## 監査と保存
E135で監査済みの共通学習/評価処理を用いる。親hash/元モデル保存値照合、ソース凍結。全3親全層graph/eager一致・保存統計復元・EMA更新を再測定して復元。既存全段階数値監査は同一感度核hashを確認して参照。全stepでCPU順位列挙・合法性、全採否評価の先頭chunk graph/eager一致。全checkpointコードをstepログから再構成、勾配からEMA/t・CPU候補選択・S/G採否・初回例別評価・終端再評価・同一prefixを監査。全ソース/親/結果/checkpoint/勾配/score/ZIP/SHA256保存。失敗時停止し条件を結果で変更しない。
