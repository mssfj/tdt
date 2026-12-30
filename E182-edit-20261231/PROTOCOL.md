# E182 preregistration
Base 090f5ce1b2e4d89b6ab0c49c3c0e4e1107870dbd. [Discussion](../E181-swap-20261231/DEBATE_E182.md).
 E182 実施用の統合計画
### 条件
新規初期seed182005～182016の12親、過去親digest照合。Same256-BClip、境界64、層1/7/13巡回、8受け手、16物理辺提出（両符号が上位の場合は最上位符号のみを提出）、純正解増→margin→ID、完全同点無更新。直接符号反転は禁止。BP/STE/公式val/test/GPUなし、CPU1スレッド。

### Bと更新列
先に各親層化B1024、計12,288枚を元ID・生画像で非重複に確保。全B画像を全親/全方式の更新列から除外（生画像重複含む）。残り最大37,712画像を更新に用いる。各親の順序事前固定、各方式に共通、非復元巡回で尽きたら次の事前固定乱数順。実固有・割当・各役割延べ数・巡回数と過去監査/選定との重複率を記録。今回のBは訓練からは隔離されるが研究履歴からの完全未使用ではない。

### 3方式、候補比較
- Open（従来）：128ゼロ物理辺×両符号、256有向候補。E181のδ計算。
- Wide：112共通ゼロ物理辺×両符号＋32別ゼロ物理辺×事前乱数片符号（正16、負16を無作為割当）、256有向候補、144物理辺。
- Edit：112共通ゼロ物理辺×両符号＋32非ゼロ物理辺×合法隣接削除（±1→0、作用符号−w）、256有向候補、144物理辺。削除後は再開通可。
Wide/Editは同じ受け手・112共通枠の抽出乱数、追加32の受け手配分・優先順を共有し、現状態における合法集合から抽出。Wide/Editのδ中央値は両符号の共通112枠の合法局所変位から計算、同じBClip計算式・境界。Openも同じ受け手乱数・候補優先順を用いるが従来128枠のδを使う。分岐後の候補集合・δ数値は状態依存。候補不足は同じ8受け手集合内だけで決定論的な受け手補充（各状態で不足数/配分を記録）、必要数に達しなければそのattemptを無更新。削除の不足を追加枠で置換しない。追加枠のWide非選択逆符号代理得点を診断のみ記録（実際の提出/採択には使わず、同じresponseを用い追加実測しない）。削除の16提出への特別枠なし。同等予算下の候補生成方式全体を比較し、作用タイプ単独の因果を断定しない。

### 時間・ログ
各親各方式10秒、36本×10=360秒（固定実時間、暖機を別状態で行い復元、実行順を固定乱数で回転、候補生成から更新・必須ログまで含む。同一ホスト一スレッド、負荷記録）。各36本最低96attemptまで不足分追加（10秒結果に含めない）。0,4,10秒、48,96attemptを全軌跡凍結後B評価。計上上限600秒、残り240秒で事前ベンチ/追加試行/凍結後監査/必要診断。事前ベンチで不足見込みならHOLD、途中で親数や条件変更しない。全ログ・状態ハッシュ・時刻・候補残数、操作別候補/提出/採択、初期辺/追加辺削除、再開通・往復、純正解増>=1採択とmarginのみ採択を層別に記録。副診断は各親Editで最初に実採択された追加・削除（可能なら純正解採択/マージン採択それぞれの初回、事前固定）の前後状態を選び、凍結後Bで監査。該当なしはなしとして記録。これは観測診断でStrictの反実仮想ではない。全軌跡・副診断選定状態・B番号SHA凍結commit後、Bを通常forwardで初評価。

### 事前ゲート
G0：600秒内全36本完走、96試行分、合法性、状態再生、B重複0、事前凍結、直接反転0。欠測・不整合はHOLD。
G1：10秒EditのB純増合計が正、OpenおよびWideそれぞれを36以上上回る。各比較で8/12親以上非劣かつ勝数>敗数、最大正寄与一親を除外しても差が正。未達は編集優位STOP。
G2：Editの削除が8親以上で実採択、非ゼロ増分合計がWideより少ないこと。G1とG2両方で編集方式の継続検証GO。それ以外は原因を診断。
G3副診断：等48・96、4→10秒継続、B救済/終端初期正解喪失/観測再悪化・CE/平均margin、削除直後の監査差、採択/拒否・追加/削除・marginのみ・往復・密度・候補数/提出数/不足・実時間/固有画像。主ゲートを救済しない。Strictは未介入。短期修正可能性に限定、収束や飽和・削除の一般優位を断定しない。


## Implementation choices
E180 split with seed 1820000. B first. Train order default_rng([182,j,cycle]). Cyclic rotation of permutation seeded 1829999. Candidate seed 18200000+10000*j+i for zero-based parent j and attempt i. Random receiver order and per-receiver random ordering of ALL sources before legality filtering. Take common 112 in round robin, then 16 more for Open, 32 more for Wide, or 32 deletions for Edit. Each phase cycles over same eight, skipping empty rows. No replacement from outside. Wide sign permutation independently seeded at candidate seed + 1000000. Physical-edge dedup after stable sort by descending proxy score. Zero-delta receivers use zero response. Diagnostic first accepted per operation and each gain category (positive and margin), across complete logs including marked overtime. Reopening after deletion allowed. Track each repeated physical edit and whether it exactly reverses previous action.
Single thread. Budget counts bench/train/audit including imports. Excludes synthetic unit tests, offline summaries and transfer. Preflight seed 5000 uses disposable first three-step warmup then three measured layers for each method. HOLD if elapsed + 12 times sum of max(10,96 times mean step seconds) plus one step per run plus 80s reserve exceeds 600. Mandatory step records built in memory before timestamp. No retries based on observed outcomes.
