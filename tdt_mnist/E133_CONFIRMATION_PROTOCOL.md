# E133：E62/E104長期追加seedとE104/E66診断
2026-09-24、ユーザー承認済みの次実験。実行前固定。

## ① 長期再現性
E132を変更せず、追加の原初期化seed1/2でdirect_control/e62_memory、moment_control/e104_initial_pooledを各3600秒、計8run/約8時間。モデル・段階切替・統計移行・学習則・評価頻度・固定時間停止はE132と完全共通。データRNG1325000+seed、方向1326000+seed。seed1は候補→対応対照、seed2は対照→候補の順。全8runを途中結果で打ち切らない。E66長期追加seedはこのキューに含めない。

一次は固定終端精度。CE-bestの精度/CEと終端CEを別々に報告。発見seed0はE132として別列、今回の確認seed1/2平均に混ぜない。確認2seedの終端精度差平均+0.04pp以上・両seed非悪化なら「長期追加seedで精度改善再現」、それ以外未達。CEは拒否条件にしない。各対応差、平均、seed0の参考差を記録し、有意差/同等性/最終採択/test優位を主張しない。初期化seed1/2は短時間実験で利用歴がある。validationも再利用。

## ② E104の例別分解
学習前にE132のmoment_control/e104_initial_pooledのlast.ptとbest.pt（計4）を固定。追加seedでは各対照/候補のlast/bestも同じ解析。全train50000とvalidation5000をchunk256で評価。真ラベルCE、予測クラス、logitsを保存。margin=z_true−max(z_other)を計算し、CC/WC/CW/WWの件数、全Nに対するCE差寄与、CE改善/悪化例数、margin差の平均/分位点、真ラベル確率exp(−CE)の変化を保存。誤分類継続群の正/負CE変化量と、CE悪化量上位1%/0.1%の集中率を固定して記述。量は純差の比率と混同しない。正解化/誤分類化=argmax正誤で定義、margin=0のtieは予測で判断。max-logitやmarginを校正の証明とはしない。

## ③ E66数値感度
E132のmoment_control/e66_batch2048のlastを主対象、bestを副対象として固定。②と共有する対照を含め合計6モデル。train/validationをchunk256/1024/8192（端数は実サイズ）で同じ例順・FP32通常forward評価。validation5000では8192指定は5000一括。各形状の誤分類差/CE差と対照間の例別予測一致を保存。主2例差が全形状で正なら「検査した形状では正方向維持」、一つでも0/負なら微小精度優位は形状非頑健。任意のchunkを追加探索しない。結果はE66の追加seed優先度判断にのみ使用し、E62/E104キューは変更しない。

②のE104もseed0では③と共通の3形状で感度を併記。追加seedは主256のみで事前固定。test/diagnostic holdout利用0。診断による候補選択やcheckpoint変更なし。E132 manifestで入力checkpointを照合、複製SHA256保存。主256validationを保存checkpointに一致させる（精度同一/CE差<1e-6）。numpy独立CE/marginとtorch出力照合、分解和=総差、CW−WC=誤分類差を監査。

ソースを凍結し、E132で監査済みの同一計算器/全段階を確認。追加学習開始前に既存全段階監査の参照hashと実装同一を照合、初期コード/scaleと初回graph/eagerを確認。各段階の統計復元は元学習器の厳密照合を維持。過去監査を新しい数値測定と偽らない。長期後は全stepから全checkpoint再構成、採否・work・統計移行・CSV選択・終端を独立監査し、報告/ZIP/SHA256保存。

tmux tdt-e133/e133でGPU1枚・順次。診断終了後に長期キュー開始。30秒ごと進捗/latest保存、失敗時は記録して停止し自動再試行しない。新しい手法合成や追加長期条件を結果に応じて増やさない。
