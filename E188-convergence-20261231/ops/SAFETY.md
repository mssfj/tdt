# E188 ホスト停止補助（研究条件は不変）

[公式API](https://docs.vast.ai/api-reference/hello-world)・[環境変数](https://docs.vast.ai/guides/instances/docker-environment)・[課金](https://docs.vast.ai/guides/instances/pricing)。個別契約の強制上限と同等の保証はない。停止中もディスク課金あり。コンテナキー自体には起動・削除権限もあるので秘匿し、ここでは当該IDへの停止PUTだけを使う。

1. **契約前**にDot側で独立した時刻・請求監視、障害時の外部stop、逐次退避先を用意。契約開始UTCと実際の新規契約IDを外部記録する。READMEのrental.jsonは起動直後に一度だけ作る。停止中ディスク料、転送量、税等を含む安全側の上限を使う。上限不明、残額不足、外部監視不能なら開始しない。
2. **ホストセットアップのみ**で以下を起動。EXPECTED_IDはDotが契約IDから別途渡す。環境ダンプ・キー表示・アカウントキー代用は禁止。研究用シェルは引き続きCodex限定。

```bash
set +x
umask 077
: "${EXPECTED_ID:?}" "${OUT:?}"
nohup setsid python3 -I -u "$PWD/ops/watchdog.py" "$OUT" "$EXPECTED_ID" </dev/null >>"$OUT/watchdog.log" 2>&1 &
sleep 2
tail -n 2 "$OUT/watchdog.log"
```

3. D＝契約開始＋min(8時間, (10ドル−固定費)/時間単価)。DotがarmedのIDと期限を独立計算して照合し、30秒heartbeatの継続を確認。D−40分でSTOPを書き、D−20分（最長7時間40分）で停止要求。D−40分までに必要時間が入らなければ開始せずHOLD。学習側の既存15分余裕だけに依存しない。STEはseed間停止なので前倒しする。期限に関係なく完了次第保存・照合・削除する。
4. Dotは契約直後から少なくとも毎分、当該IDの実状態・請求/残額・ログを外部確認。90秒heartbeat欠落、監視断、価格上振れ、期限不整合なら外部から即停止。停止要求は1回12秒上限、10秒間隔で最大6回。HTTP 2xxとsuccess=trueでも受理のみ。停止時にログが途切れ得る。D−20分にDotも実停止を確認し、未停止・不明なら直ちに外部停止を行い再確認。ホスト障害やAPI不通で失敗し得る。
5. 未保存時も停止を延期せずディスクを保全。再開可能性は保証されないので稼働中から退避する。予算内で速やかに回収し、秘密を除いたGitHub成果物を再取得・SHA照合後にのみ削除し、請求終了を確認。未回収で予算逼迫時は即報告し、無断再起動・追加支出・削除をしない。

模擬検証は `python3 ops/check_watchdog.py`。実API、実課金、停止後の回収は未検証。
