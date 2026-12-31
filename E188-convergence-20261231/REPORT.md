# E188 CPU G0結果

**CPU G0 PASS。GPU G0、pilot、STE再学習、本学習、公式testは未実行。** [合意計画](../E187-fixed30-20261231/DEBATE_E188.md)と[補足](../E187-fixed30-20261231/E188_G0_REVIEW.md)に基づく。

- dev基点 3b2b288151cd350474d58f44b62d6677b0a81ccf。事前登録 ec758759cdf801ca077e1c74d1d5405a4961ff23。CPU実装・証拠 ef17b007aeb216f3785a9889b3b992f4179aa8f9。
- Python 3.12、torch 2.9.1+cpu、単一スレッド。絶対パスでrun.py cpuを実行。[ログ](cpu.log)、[生データ](proof/cpu.json)。追加したテスト専用JSONL改行の誤りは[失敗記録](fixture-failure.log)を保存し、本体のwriteを使って修正後に全件再実行した。rental.json未設定でsmoke入口が停止することも確認した。
- 99,954重み、幅81、16線形、7残差、gain 0.5、A8、ReLU、pre-RMSNorm、FP32残差、固定scaleと9×10入力。historicalのinitialとforwardでseed0/1/2および188005/188006の初期コード・scale・出力が一致。実際のCUDA STEの実効値照合はGPU段階。
- 16層×6有向遷移96件すべて、非零活性の辺を選んでtarget代入、実行列からのsuffix、通常forward、独立参照forward、他辺不変、復元、commitと旧trace失効を検査。反転は差±2で一度に反映。残差は0・15で不要、隠れ層で正しいblockを検査。**実行列を用いたsuffixは96件完全一致**。一方、局所変位を加算した経路は8件8標本で事前のlogit許容差を超え、最大絶対差0.029753983。全8件で最初に分岐するA8丸め境界の値を記録し、事前許容条件を満たした。採択には通常forwardを使う。
- 正負16応答と個別注入、各層の独立BClip得点を照合。3状態×16層×K4/K8の96件で順位・採否・コード更新一致、94件採択、2件拒否。部分候補・空候補・同点・不合法・重複・例外時復元、61/200、30N、収束・予算、K/N閾値を検査。16試行ログ再生、保存復帰後の次試行、後半の独立train診断も通過。
- 元ID・生画像で50,000枚一意。45,000枚と監査5,000枚は重複ゼロ。E187までの記録から監査の4,984枚が過去監査、全5,000枚が過去選定に使用済み。未知汎化評価ではない。[pilot ID](proof/pilot_ids.npy) SHA256 3e170729c912b32f0a5397d897c87582c527d4c4fb7da16ad695a206b70cbc16。CPU JSON SHA256 411f05b243732758ebaf030d2f06b42ecde4bd9dc0857512f5b750c316305a01。
- 実GPUでのA8丸め差、順位・採否一致、固定形状eagerのメモリ安定性、Graph capture、性能、費用、収束は未確認。CPU結果だけでGPU G0を通過扱いにしない。[起動・中断・保存](README.md)。
