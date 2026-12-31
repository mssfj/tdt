# Dotへの引継ぎ

## 契約前

認証済みVast.ai外部管理者が実際の単価・容量・課金単位・残高、外部停止権限、毎分以下の独立監視、退避先、実機Codexを安全に使える認証経路を確保する。現環境では確認できず、契約・認証・削除は行っていない。既存launcherの自動削除、資格情報の複製、SSH終了と契約寿命の連動は使用しない。監視はチャットや学習プロセスが終了しても続く外部サービスで行う。実停止と削除は別操作。実サービスの未検証部分を模擬試験で代替しない。

単一RTX 5060/5060 Ti、driver 580.65.06以上、CUDA 13以上のdevel環境、sm_120、150 GB。実オファーの最悪値をops/quote.template.jsonのコピーへ入力し、契約前に外部で python3 preflight.py quote.json を実行する。価格は稼働・150GB分を含む毎時上限、固定分に転送・税・停止保管・削除・切上げ等の上限を含める。残高は5ドル以上を保守的に要求。時間は秒。起動から校正完了7200秒以内、1枝予測はI/O込み、24枝分×1.10、診断1800秒以上、退避・削除2400秒以上。共有prefixの節約に依存しない。例として7200+24×3500×1.1+1800+2400=103800秒。固定$0.30、毎時$0.14なら$4.337。これはテスト値であり実見積ではない。不明・不合格なら契約不可。校正後と各枝前にも再見積。

## 起動

課金開始UTC秒と新規IDを外部保存。期限Dは開始+min(108000,3600×(5−固定費)/毎時上限)。即時に外部監視を開始し、そのIDだけを対象に遅くともD−1200で停止する独立タイマーを登録。起動・校正が合計2hに達する前にも未成立なら停止。停止判定、実状態照合、課金、転送、監視履歴は外部で記録する。

管理用の初期化で公式Codex CLIを導入（例 npm install -g @openai/codex）、安全な対話認証を行い、codex --version と codex login status を確認。アカウント鍵は外部に限定。以後ホストでの構築・診断・学習シェルは現地Codexだけが実行する。リポジトリの必要ソースのみ転送。専用空ディレクトリOUTに、検証済み見積JSONと同じ項目にinstance、start_unixだけを加えたrental.jsonを一度書く。個人情報や鍵禁止。EXPECTED_IDは外部の記録から独立に渡す。

```bash
set +x
umask 077
: "${EXPECTED_ID:?}" "${OUT:?}"
nohup setsid python3 -I -u "$PWD/ops/watchdog.py" "$OUT" "$EXPECTED_ID" >"$OUT/watchdog.log" 2>&1 </dev/null &
unset CONTAINER_API_KEY
```

コンテナ固有鍵は監視補助だけが使用。別シェルでも研究プロセスには渡さない。armedのID・期限と30秒heartbeatを外部照合。外部系は実API照会に基づきops/external.template.jsonの全欄を実値でOUT/external.jsonへ60秒以内ごとに原子的に更新（utcとdeadlineはUnix秒、deadlineはD、upper_total_usdは最終総額上限）。ファイルのみの疑似監視は禁止。監視断、90秒経過、上振れ、異常なら外部から即停止、状態再確認。D−2400でSTOP、D−1200でホストも停止要求。HTTP成功は受理に過ぎない。停止不能なら直ちに外部から再試行。E188 ops/SAFETY.md参照。

```bash
set -euo pipefail
unset CONTAINER_API_KEY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
python3 -c 'import torch,numpy; print(torch.__version__,torch.version.cuda,numpy.__version__)'
bash build.sh gpu
bash inputs.sh
python3 run.py gpu "$OUT"
python3 verify.py "$OUT"
bash pack.sh "$OUT" "$OUT-parts"
```

実行中から暗号化経路で完了ファイルを退避。実行失敗時も独立にpack.shで回収する。専用OUT内の研究用JSON・JSONL・pt・npzだけを扱う。公開前に内容と秘密除外を点検し、監視ログ・料金・停止・環境・異常ログも別途秘匿情報除去後に保存。GitHub dev/E193に分割保存し再取得、部品ディレクトリで以下を確認する。

```bash
sha256sum -c SHA256SUMS
mkdir restore
cat run.tar.gz.* | tar xzf - -C restore
python3 /path/to/E193/verify.py restore
```

全成果物照合後にのみ削除し、課金終了と最終時間・金額を別途再確認して記録。終了次第期限を待たず回収する。未回収でも停止は遅らせず、停止中の保管課金に注意し、予算切迫時は即時報告。無断再起動・追加支出・未保存削除は禁止。未完走時はstatus.jsonと途中ログを残しINCONCLUSIVE。

