# E193 運用改訂 | mssfj

mssfjの指示により固定金額・30/36時間の上限は撤廃。新規1台だけで起動・120N校正全体を2時間以内に完了。自動契約・再開・決済設定変更・手動入金なし。前回69148507は保守的に5580秒、表示残高差0.57ドルとして別記録を保持。初回のCやゲートは流用しない。GPUは親Dotが管理し、実機内操作は導入済みの現地Codexから行う。

## 時刻と料金

16NでR0の壁時計を120Nに線形外挿し、準備時間と照合300秒を加えた参考予測をearly.jsonに保存する。成績は読まず、16Nの予測自体では止めない。従来の起動・校正2時間制約とその進捗判定は維持する。初期の独立監視期限Dは課金開始＋48時間。校正後と各枝完了時に次式で更新。監視は別セッションで初回校正と完了枝数、通番、計算結果を照合し、更新は最大25回。進捗のない延長は禁止。

- Wは校正の実測C、校正R0の壁時計、各完了枝の実行＋退避秒の最大値。nは完了数。T=(24−n)×1.10×W。共有prefixの節約は見込まない。
- 残り見積R=T＋診断秒（最低1800）＋転送削除秒（最低3000）。D=見積時刻＋R＋max(3600,0.10×T)。初期48時間を超えることがある。budget-00～24.jsonとwatchdog.logのreforecastを確認。予測総額は課金開始からの実経過＋Rに上限単価を掛け固定費を加算したもの。最終請求は別途記録する。
- 親Dotは20:33 JSTにAuto Top-Up有効、残高10ドル未満で10ドル自動入金、表示14.70ドルを確認。新契約時に現況を確認してauto_topup_verifiedを設定。falseの場合はDを開始＋(残高−固定費)÷時間単価でさらに制限し、Rが入らなければ停止。APIから継続的に残高を読む機能はない。外部の実確認で決済失敗、予算不足、異常があれば即停止。
- 監視間隔20秒以内。worker.liveは処理中に約15秒周期、progress.liveは1Nごと。開始後600秒超の生存通知途絶または900秒超の進捗途絶でSTOPを書き、最大300秒の退避猶予後に停止。診断や圧縮もこの安全条件に従う。無期限の待機は行わない。

## 契約前の外部作業

1. RTX 5060 / 5060 Ti 1枚、driver ≥580.65.06、CUDA ≥13.0 devel + nvcc、sm_120、150GB。Python 3.12、対応torch CUDA版、NumPy、Node/npm、GNUツール、setsid、HTTPS、コンテナ固有キーと契約IDが利用可能な環境を選ぶ。承認済みの安全なCodex認証手段、暗号化退避先、停止後の回収方法を先に確保。既存launcherの自動削除・鍵複製は使わない。
2. ops/quote.template.jsonを外部でquote.jsonに複製。実オファーから稼働とディスク込み毎時上限、転送・税・停止中保管・切上げ等の固定上限、利用可能残高、各秒数を記入。自動入金未確認なら見積全額を残高で賄えること。上限不明の転送・無期限保管を許可しない。試算は起動校正＋24×I/O込み1枝秒×1.10＋診断≥1800＋退避削除≥3000。共有prefix節約に依存しない。例として7200＋24×4600×1.1＋1800＋3000＝133440秒（37時間4分）。実見積とは別。全項目を実確認後のみverified_quoteとbackup_readyをtrueにする。
3. 親Dotが30分以内ごとのブラウザ実確認を準備。常時外部監視はない。実確認を装うファイル生成は禁止。契約前に以下をE193から実行。失敗なら契約を見送る。

```bash
python3 preflight.py quote.json
python3 ops/check_watchdog.py
python3 test_ops.py --ops-only
```

## 契約直後

親Dotは契約開始UTCのUnix秒（不確実ならクリック直前の早い側）と新規ID、初期D＝開始＋172800秒（残高制限時は上記の短い方）を外部記録。ホスト確認完了までブラウザを離れない。起動不能・認証失敗・時刻不整合なら即ブラウザ停止。実IDと開始秒を次の2変数に設定して外部で作成する。

```bash
: "${EXPECTED_ID:?}" "${START_UNIX:?}"
python3 - "$EXPECTED_ID" "$START_UNIX" <<'PY'
import sys,json
q=json.load(open('quote.json'))
assert sys.argv[1].isdigit()
q.update(instance=sys.argv[1],start_unix=int(sys.argv[2]))
with open('rental.json','x') as f:json.dump(q,f)
PY
```

正規のホスト初期設定で公式CLI導入と安全な対話認証（npm install -g @openai/codex、codex login、codex --version、codex login status）。以後ホストのシェル操作は現地Codexのみ。アカウントAPIキーやログインファイルの転送・表示・環境ダンプ禁止。devのE193とE188-corrected-69089235を隣接配置し、rental.jsonはリポジトリ外の /workspace/rental.json に安全に渡す。EXPECTED_IDは親Dotがブラウザで確認した値を独立に指定。以下はE193内で現地Codexが実行。

```bash
set -euo pipefail
set +x
umask 077
export EXPECTED_ID="${EXPECTED_ID:?}"
export OUT="/workspace/e193-$EXPECTED_ID"
mkdir "$OUT"
cp /workspace/rental.json "$OUT/rental.json"
sha256sum -c SHA256SUMS
python3 preflight.py "$OUT/rental.json"
bash ops/arm.sh
unset CONTAINER_API_KEY
```

arm.shは実API GETのIDとrunning、独立セッション、2回以上のローカルheartbeatを確認。親Dotも表示されたarmedのIDと開始秒、stop_utc=D−2400、drain_utc=D−最大(3000,退避削除秒)を照合。別セッションからheartbeat更新とホスト時刻を確認。不一致・監視不能は即ブラウザ停止。GET成功だけでは停止権限や実停止は証明できない。実機でのPUT確認は終了時。起動後から退避を開始し、継続的に完了済みチェックポイント・ログを外部へ複製する。停止直前の一括転送に依存しない。

## 現地Codexで開始

```bash
set -euo pipefail
unset CONTAINER_API_KEY
export OUT="/workspace/e193-${EXPECTED_ID:?}"
tail -2 "$OUT/watchdog.log"
nohup setsid bash ops/start.sh >"$OUT/worker.log" 2>&1 </dev/null &
```

ops/start.shはGPUビルド、入力照合、本番入口、検証、分割保存を順に行う。研究プロセスにはコンテナ鍵を渡さない。外部側は30分ごとに対象ID、状態、料金・残高と予測、ホスト監視と退避の進行を確認して時刻を外部保存。確認不能・料金上振れ・監視停止なら即ブラウザ停止。校正の2時間到達前、D−40分の自動停止後にも確認し、遅くともD−10分には実停止を外部確認。確認できなければ即ブラウザ停止して再照合。

ホスト独立プロセスはUTCと単調時計の早い側を使う。校正未成立で2時間に達した場合、またはSTOP_NOWがあれば直ちに停止要求。完了・異常終了・STOP・退避期限から最大5分で停止要求し、いずれもD−40分を待たせない。バックアップ済みなら現地Codexで touch "$OUT/STOP_NOW" を実行して早める。停止PUTは最大6回、各API呼出12秒上限、10秒後にGETで状態を確認。受理だけでは成功扱いしない。ホスト障害・API断で保証はできない。停止中も保管課金がある。

## 自動退避

校正終了、各枝end.json確定時、正常・例外終了時にbackup.pyが個別tar.gzを作成し、全ファイルを展開読み取りしてSHA256一致後にアーカイブと.sha256を順に確定。未完ログも可能な限りterminalに含める。既存アーカイブは上書きしない。SIGKILL、ホスト障害、ディスク満杯による未退避に注意。
既定の保存先は同一ホストの `$OUT-backup`。別ホストのマウントが利用可能ならstart.sh起動前に新規専用パス `export E193_BACKUP=/mounted/secure/e193-$EXPECTED_ID` を指定できる。マウントでなければ外部へのコピーが必要。親DotはJupyter経由で確定した組を逐次回収する。SSHが設定済みなら外部のLinux受信機で `INSTANCE=実ID HOST_ALIAS=既知ホスト別名 DEST=/secure/受信先 bash ops/pull.sh` を定期起動可能（既定パス専用、rsync必須、1回約15分＋転送時間、受信側のSSH鍵のみ）。外部転送は実機未検証。転送量と所要時間を監視し、同一ホストのバックアップだけで削除しない。

退避先で復元する場合は新規restoreにcalibration、全seedの枝、terminalの順で展開する。

```bash
set -e
sha256sum -c *.tar.gz.sha256
mkdir restore
for f in calibration.tar.gz 19300?-*.tar.gz terminal.tar.gz; do tar xzf "$f" -C restore; done
python3 /path/to/E193/verify.py restore
```

## 回収

異常時も pack.sh を新規出力先で使い、途中ファイルと失敗記録を回収。専用OUTのJSON/JSONL/pt/npzを対象とする。料金・実状態・watchdog.log・worker.logも別途安全に保管。公開前に個人情報・秘密を点検し、GitHub dev/E193に保存、再取得した部品ディレクトリで以下を確認。

```bash
sha256sum -c SHA256SUMS
mkdir restore
cat run.tar.gz.* | tar xzf - -C restore
python3 /path/to/E193/verify.py restore
```

照合後すぐ削除し最終課金終了と総額を確認。未回収でも停止は延期しない。未回収・停止不能・残高逼迫は即報告し、無断の再起動、未保存削除、追加支出はしない。期限超過・未完はINCONCLUSIVE。
