# E169 候補生成と集合選抜

基点は [E168のコミット](https://github.com/mssfj/tdt/commit/6234c9801c2bc7a8a034d21adffc67d4a92091ea)。このブランチのリポジトリ内で実行する。条件は [PROTOCOL.md](PROTOCOL.md) に固定した。既存ファイルの編集、学習、外部への結果送信は行わない。

**実行可能なのは探索12単位のみ。** E157 の両 manifest で中後期親は seed 0–2 のみ。確認用 seed 3,4 は揃わない。確認フェーズは起動せず最終判定は未判定のまま。確認600秒の転用禁止。

## 準備

Linux、Python 3.11以降、NumPy、PyTorch 2.9以降と対応する torchvision、curl。GPU では RTX5060/CUDA13 対応ビルドが必要。環境に合う Python を使う。依存するファイルは同じコミットの tdt_mnist/（v7 と v6 の感度エンジン、関連モジュールを含む）、doc/experiment_archive_parts/{manifest,release-assets}.json。E168 自体の実行や v6 の全ZIP復元は不要。以下はリポジトリ直下から。

```bash
cd E169-selection-20261230
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python restore.py
CUDA_VISIBLE_DEVICES='' python test_e169.py
CUDA_VISIBLE_DEVICES='' python run.py smoke
```

restore.py は E168 の部分復元に基づく。公式GitHub Releaseの検証済みメタデータと part089・006（計約73 MB）から parents/s0-middle.pt と parents/s0-late.pt を取り出す。parents/meta を含めた同一一式の持ち込みも可。復元後の再実行はローカル照合のみ。`python restore.py --inventory` はメタデータだけを照合する。CPU smoke は合成入力、候補ID順、最大24遷移。初期親と、復元済みなら中期・後期親で実行する。テスト内の一時集計は合成データで、本番台帳や集計には入らない。

GPU実行前に ../tdt_mnist/data/MNIST/raw/ に標準の展開済み train-images-idx3-ubyte と train-labels-idx1-ubyte を置く。torchvision の MNIST ローダーは通常 t10k-images-idx3-ubyte と t10k-labels-idx1-ubyte も存在確認する。公式testを採点しない。既存データがない場合に限り、準備環境で次を使える。

```bash
CUDA_VISIBLE_DEVICES='' python -c "from torchvision.datasets import MNIST; MNIST('../tdt_mnist/data',train=True,download=True)"
```

## 本番と再集計

```bash
python -u run.py explore
python run.py report
```

GPU起動は explore のみ。worker.py は直接実行しない。親監視と子のタイマーで制限し、完了済み単位をスキップする。同一ディレクトリの同じコマンドで残時間内の再開が可能。残枠不足・時間切れは終了コード124。通常終了0は探索コマンドの終了を示す。確認は `python run.py confirm` で理由を表示しコード2で停止する。再集計は CUDA 不要。GPU の割り当て・解放やレンタル料金の管理は行わない。

- results/budget.json は累積台帳とソース指紋。env.json と setup-*.json に環境・データ・準備費を保存。プロセスごとの予約・経過は台帳を参照する。
- results/時期-seed-層/ の frozen.json は提出、候補、標本、照合結果。proposal.npz は例別d、A.npy は全候補×1024例の通常forward正解差。oracle.json はA正解数増分。done.json はハッシュ、各区間秒、PyTorch最大割当バイト。隠し一時ディレクトリは未完。
- report.py はハッシュ、提出再現、全件監査、形状差を検査する。results/REPORT.md、report.json、summary.csv に完了分を出す。全方式の時計に全候補監査時間を重複計上しない。計測区間の和と台帳の総実時間は別物である。
- results/ 一式とログを回収する。parents/・MNIST・資格情報を同梱しない。ソースや台帳を変更して再試行しない。

実行時間は未測定。E168 の既存 GPU では全候補A監査が平均約5.9秒/単位だった。E169 の探索は最大300秒で停止する。異なる GPU と形状で同じ速度になる保証はない。
