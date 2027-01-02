# TDT-v8 E195-A / mssfj / 2027-01-02
**分割確認待ちの事前登録案。safe.sha256 の別コミットで確定するまで実データ校正・監査を開始しない。** E194 へのアクセス禁止。新規学習なし。計画 1b84e6cd1f47fefe4e88b946419063a198028984。

E193 S の完走順や成績を使わず番号順 193001–3、f10/50/100（C比。初期は初期化直後でなく10%、30NまでR0共有）、別開発親193004 f50。元の歴史的訓練例の再監査で汎化評価ではない。E193 train 44880と別途確認した安全なID集合の積をソートしてPCG64 195001で無復元順列化。先頭から開発1280、A256、Q1024、予約1024。集合を全単位で共有。予約は読出し対象外。公式val/test、E193 D/Q、E194評価を除外。独立確認は別登録。親ごとPCG64 [195,seed,f]で4行無復元、各4列無復元。

層14（0始まり）の線形出力、A8復号入力×固定scale×コード差がd。残差係数0.5は後続で一度だけ掛ける。射影は倍精度の全交差項込み。実CEは候補行を先頭からFP32順序固定再計算しRMSNorm→A8→最終線形→倍精度CE。stayを含む辞書順81状態、同値stay優先、次に先頭。感度はE71系のCE差分のみで履歴なし。開発fixtureで固定したρ=.2（既知反例に合わせた固定値）、幅±1、刻み1/16、0から絶対値昇順で負優先。中心±1刻みでgとh、w=.2+max(h,0)。等方感度−g/.2、曲率感度−g/w、近接は例別CE+.1r²最小。等方重み.2、曲率重みw。全方式同じ候補。A実CE最小とstayも比較。

単位毎に全forward 1、後続forward数はstay 0、感度各3、近接各33、実CE 81、Q評価専用81＋全1。バッチ単位。共通traceと候補生成を各方式に計上、射影にはdも加算。方式時間は選択処理の壁秒、データと親読込、共通抽選と記録は全体CPUのみ。Q gain=stay CE−選択CE、harmは負、missはstayかつoracle改善（分母全件）、regretはA最良との差。seed内12単位平均後3seed等重み。各近接は対応感度に対し平均gainと平均差が正、各2seed以上正、平均gain/平均秒が劣らない場合のみ確認候補。未達は不採択。全体2 core-hours。開発4単位CPU×36（本走の4倍余裕）+600秒で7200以上なら登録し直す。1プロセス1800秒上限。費用はCPU秒、GPU追加費なし。

歴史照合は計画、doc/tdt-v6-paper/technical_report_ja_E159.md、E192/DEBATE_E193.md、E193/results/run-69170272/README.mdに基づく。E71の感度RMS＋7候補CE/guard、E127のtrain優位とval劣位、E134の候補不足12/48、E142の検証悪化21/54を踏まえ候補固定と独立再測定を分離。E149–151のペア再順位、152–153のRMS比較、154の有限変化誤差、155–156周辺の活性化・条件依存、157–159の対角補正に対し実後続と全Gramを比較。E188の100k A8を維持し、E189 STOP、190-D順位診断、191–192短期軌道、193 S切替の継続学習成績とは比較しない。Aの判定をBに流用しない。

## 再現
Python 3.12、torch 2.16.0+cpu、numpy 2.3.5。親ディレクトリに hashes.json のouter 4本と E193-restart.tar.gz (SHA256 f74b2963117522a7a99af36772432b28f38c2cd80856f86124156bf5d3652421) をLibraryから置く。親で tar xf E193-restart.tar.gz 後、本ディレクトリで以下を実行。setup は既存CPU関数のみ抽出。監査用原本は外部保管を維持。
    
    python restore.py
    bash setup.sh
    bash run.sh test

分割確定後のみ以下を実施。blindの予算確認とA.jsonの固定を挟む。

    bash ../E193/inputs.sh
    bash run.sh blind
    bash run.sh A
    sha256sum A.json | cut -d' ' -f1 > A.sha256
    bash run.sh Q
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python check.py
