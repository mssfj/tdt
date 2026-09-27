# E138：後半のマージン採否と終端精度
2026-09-25実行前固定。E137で交互順位の平均改善は再現せず。E134の候補見落としとE135の整数誤分類採否の不安定さを踏まえ、連続マージン指標によるS/Gを検査する。E42の原初期化B128・softplus採否、E96の後半「提案感度だけ」変更（採否CE）とは区別する。

## 共通親と条件
E134〜E137と同じ元の感度方式1時間終端parent seed0/1/2のコード・固定scale・16層first/second/tを全run復元。短期実験の子モデルを使わない。各30秒、3方式×3seed=9run：
- control：通常CEをSで最小化し、Gでも厳密減少なら採択。
- softplus：margin=z_true−max(z_other)、平均softplus(−margin)をS/Gで用いる。
- sigmoid：平均sigmoid(−margin)をS/Gで用いる。温度1固定、極端な誤分類の寄与を飽和させる。
同点は候補順でstay優先。候補生成は全方式でCE有限差分＋保存RMS、通常順位1〜32のnested k0/1/2/4/8/16/32、候補7。採否以外を変えず、順位外・交互方式を合成しない。提案P8192/radius.01、RMS .9/.99、ReLU/A8/固定scale/三値隣接変更、16層循環をlayer0から。
データ乱数1385000+seed、P/S/G各8192非重複。同stepのbatchを方式間で対応させる。全方式共通の通常FP32 chunk256評価器でCE・softplus・sigmoid・予測を同時算出し、集計はFP64。対照にも同じ演算費用を負担させる。親の統計はCE履歴でありマージン履歴へ置換しない。
実行順seed0はcontrol/softplus/sigmoid、seed1はsoftplus/sigmoid/control、seed2はsigmoid/control/softplus。時計内に全候補/S/G/CPU候補確認/記録/validation/checkpointを含む。準備・事前監査・終了後の再評価は別費用。30秒step境界停止。validation10秒間隔・step16/32・終端。CE-best補助保存、精度best選択なし。

## 精度判定
一次は30秒終端validation精度。対照比3seed平均+.04pp以上、全seed非悪化、親比平均非負を次の確認候補基準にする。CE改善は要件にせず、各採否指標の改善も精度基準を代替しない。chunk8192で終端の別形状確認を行い、同基準に両形状で通過すること。固定step16/32、CE-best精度/CE、終端CE、steps/採択/変更数/評価例数を副比較。利用済み3seed・短期続行であり長期採用や未知test優位ではない。全9run後停止、test/diagnostic holdoutなし、長期自動開始なし。

## 監査・保存
新評価器のCE/logsumexp・最強非正解margin・softplus/logaddexp・sigmoidを独立NumPyで検証。実モデル初回SG全例でも独立forwardのlogitsから算出し照合。全候補先頭chunk graph/eager厳密一致。親validationと既存CE evaluatorを照合。全層感度graph/eager/EMA・保存統計復元はE136と同じ。各stepCPU候補列挙/合法性、全checkpointコード再構成、勾配からのEMA/t、S/G指標別採否、初回例別配列、CE-best、終端再評価、入力/ソースhashを監査。全ソース/親/結果/勾配/score/stepログ/checkpoint/RNG/統計・ZIP/SHA256を保存。失敗時停止し条件を変更しない。
