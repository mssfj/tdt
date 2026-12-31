# E188 実行手順

[事前登録](PROTOCOL.md)・[CPU G0報告](REPORT.md)・[CPU証拠](proof/cpu.json)。リポジトリのこのディレクトリから起動する。Python 3.12、NumPy 2.3.5、CPU検証はtorch 2.9.1+cpu、torchvision 0.24.1。GPUでは対応するCUDA 13版torchとtorchvisionを使用し、実際のバージョンを記録する。過去のtdt_mnistおよびE187のファイルを保持し、展開したMNIST train-images-idx3-ubyte と train-labels-idx1-ubyte を ../tdt_mnist/data/MNIST/raw/ に配置する。公式testは最終確認まで取得不要。Python -Oは禁止。

## CPUのみの再現

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES='' python -u "$PWD/run.py" cpu --out /tmp/e188-check | tee /tmp/e188-check.log
cmp proof/pilot_ids.npy /tmp/e188-check/pilot_ids.npy
```

proof/pilot_ids.npy は元ID配列で先頭5,000が監査、残り45,000がpilot更新用。実験中の各epochは別の決定的な順列。GPU実行は同梱のCPU証拠とこの配列を照合する。分割後の再現では機器による数値差にも注意。

## GPU G0とpilot

以下はDotが契約・費用を確認した後、指定ホストのCodexシェルのみで行う。単一RTX 5060/5060 Ti、CUDA 13.0以上、driver 580.65.06以上、150GB。提供元の強制上限を利用できない場合は、契約前に[独立停止と外部監視](ops/SAFETY.md)を準備し、ホスト起動直後に装備する。研究コードは契約を操作しない。ホスト起動・保存・転送・削除まで通算8時間かつ10ドル。開始時刻は実際の課金開始UTC Unix秒、時間単価はディスク等を含む保守的上限、固定額は通信等も含めた上限を入力する。見積上限が不明なら起動しない。外部から実請求を並行確認する。監視だけでは上限を保証できない。

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OUT=/workspace/e188-results
mkdir "$OUT"
: "${BILL_START:?}" "${MAX_HOURLY_USD:?}" "${FIXED_USD:?}"
printf '{"start_unix":%s,"all_in_usd_per_hour":%s,"fixed_usd":%s}\n' "$BILL_START" "$MAX_HOURLY_USD" "$FIXED_USD" > "$OUT/rental.json"
## ここで ops/SAFETY.md の停止監視を起動・照合してから研究シェルへ進む
codex --version && codex login status
nvidia-smi
python -m pip freeze > "$OUT/packages.txt"
run188() { python -u "$PWD/run.py" "$1" --out "$OUT" 2>&1 | tee -a "$OUT/$1.log"; }
run188 smoke
run188 gpu
run188 pilot
sha256sum "$OUT/K-N.json"
```

各呼出しは別プロセス。smokeはhistorical STEと同じ3回暖機・CUDA Graph capture・潜在重みとAdam状態リセット・実効初期値照合・replayを行い、pilot学習側の画像だけを用いる。gpuは同一状態単stepのCPU/GPU検証。異常、fixture差、割当異常、時間不足、ログ欠損はHOLD。mismatch.pt等を失敗ログと一緒に保全する。事後許容値変更、対照差替え、pilotの好成績区間選択は禁止。

pilotは4本各180秒。時間超過行はwithin=false、ログ再生で除外。監査前にpilot/locked.json、監査後にpilot/report.jsonを生成する。G0開始から30分以内かつ予算成立時だけK-N.jsonを作る。費用計算には選択Kの初期と全合法状態の遅い方、監査/保存実測、10%余裕を用いる。後期相当は全合法化した短い暖機であり実後期の速度保証ではない。

## 凍結、対照、本走

pilotログとK-N.jsonを専用結果ブランチに保存しSHAを再取得・照合する。次の変数には保存済みファイルのSHA256を指定する。元ファイルを後から再計算して代用しない。関数は上と同じシェルで使用。

```bash
export E188_KN_SHA="${VERIFIED_KN_SHA256:?}"
run188 ste
run188 train
run188 freeze
sha256sum "$OUT/results.json"
```

steは元のexperiment_v59.train_bpを呼び、出力先と検証済みIDX入力の供給だけを置き換える。diagnosticは渡さない。trainは全3seed、Same256、KとNを固定。60,000行の配列にはその段階で許可したIDしか実体化しない。進行はtrain.log、tdt*/steps.jsonl、curve.json、latest.ptを確認。steps.jsonlは0始まりで、層、編集可否、受け手、操作数、順位上位、通常実測、採否、費用、独立診断を記録。候補はseed・role・iと直前コードから再生成する。layers.jsonは終端の層別集計。評価時間を含む。約2秒を安全保存用に確保し上限直前はBUDGETとする。

安全中断は別シェルから `touch /workspace/e188-results/STOP`。TDTは試行境界でlatest.ptを保存する。SIGTERM/INTも同様。通常はNごとに完全状態を保存。再開は同一機器・環境・課金開始・凍結SHAでSTOPを退避し、run188 trainを再実行する。チェックポイントにはコード、固定scale、受理数、直近拒否列、解禁状態、step、曲線、経過時間を含み、乱数はstepから再構築する。異常終了で未保存ログ末尾がある場合は自動で切り捨てずHOLD。pilotとSTEの実行中断時は自動再試行しない。STEは元エンジンのため安全中断の確認はseed間。実行全体は終了15分前を目安に停止し、別途ハードアラームを設ける。プロセス停止だけでは課金は止まらない。

freezeで全3組の成績・checkpoint・曲線・ログSHAをresults.jsonへ保存。全結果を認証情報を含めず専用GitHubブランチへ保存し、元ファイルと再取得した内容を照合する。大きいログは無損失圧縮し必要なら分割、復元SHAを確認。HOLDやBUDGETでは公式testに進まない。完走し結果凍結が確認された場合だけ公式MNIST testを配置し次を一度実行。

```bash
export E188_RESULTS_SHA="${VERIFIED_RESULTS_SHA256:?}"
run188 test
```

test.startedがあれば再実行しない。公式testは歴史的に利用済み。最終ログとofficial.jsonもGitHub保存確認し、Dotがインスタンス削除・課金終了を確認する。予算が迫った場合は事前に逐次退避し、費用上限を優先する。
