# mssfj TDT-v8 E197 固定事前登録
2027-01-02 JST。[合意](../E194/DEBATE_E197.md) 1b66694b176f403b5dfdd9532fe38e1711c93d50 を適用。既知のE196集計を踏まえた事後診断。新規スコア計算前に固定。E196-A 7f8088d950cd18aaa630c2dd01a3588a6500674a のraw.b64.aa〜afを復元、SHA256 ffc673555dd2665614153437fef0788429bf0d52d114dbedce67a9fe620b6d0e。manifestとfrozen照合。確認196100..196131、time_P/M/I/Iextra/N/Fの最終weights（共通読出し後、native不使用）。教師、A/Q全入力とラベルを元コードで一致確認。元Qのhard CEと回帰MSEを全行でauditとall.csvに照合。float64絶対差1e−10、非有限・欠測・不一致なら停止。新学習なし。

8語彙、固定埋込PCG64(19616)、2語連結、A8 ReLU/scale .5、温度4。初期2語独立一様。各位置の語対(a,b)質量を教師p(c|a,b)で(b,c)へ移す。予測前の64状態分布を第1〜16位置で等加重。Xはこの語対入力、Yは次語。全列挙可能ゆえMCなし。位置混合後の周辺entropy H、平均条件entropy Lstar、J=H−Lstar、教師soft CE L、excess=L−Lstar、F比L/LFと差L−LF、回収率(H−L)/J（J>0のみ、負許容）、旧Q hard−Lをseed別に保存。回帰は元教師が決定的なことと床0のみ副診断。

全指標はseed等重み平均、32個の対応seed行をPCG64(19701)で100000回復元抽出、全arm指標で同一インデックス、両側percentile 2.5/97.5%、linear補間。各95%区間、同時区間ではない。回収率未定義は件数開示し定義分だけ集計。nat/予測位置。A=LF−Lstar−.01LF、B1=LF−Lstar−.02、B2=J−.10。どれか上限<0でSTOP、全下限>0のみ将来検討可、それ以外INCONCLUSIVE。参考J−.01Hは不使用。Aは数学的必要条件、Bは研究選別の便宜的目安。追加実行なし。

単一CPU、GPUなし。RAM4GiB、合計14400 CPU秒。事前に先頭seedの入力復元・教師・6arm forwardを損失出力なしで測定。1000秒＋測定CPU×256、予測RSS=256MiB＋測定ピーク×4が上限以内なら続行。復元・事前測定・本計算・独立検算各プロセス上限600/600/6000/6000秒。別計算は遷移行列と独立forwardで照合。
