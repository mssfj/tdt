# E198 · mssfj · 再開後の最終判定

**STOP — 歴史的B/G再現ゲート不成立。** 初回の環境欠測（採点0件）は [初回記録](../status.json) に保持した。再開時は既存の非公開バックアップから復元でき、46入力すべて一致、CPU ordered all6 96件 PASS。固定24単位すべてを検査し、全条件一致は0件。512例の採点とordered G介入は実行していない。net・harm・介入不一致率は未測定。ゼロとして扱わない。

[事前固定](https://github.com/mssfj/tdt/commit/824f13aaeef00e26238ce3f399d6bf0bef9a197e) の対象・許容差・判定は不変。過去に選択されたequal_calls右nestedの固定監査B256であり、後期実学習B8192の再実行ではない。

|時点|単位|B最大絶対差|q一致|実G比較数|記録qでG最大絶対差|CPUの自前qで採否一致|
|---|---:|---:|---:|---:|---:|---:|
|3600 主|12|0.0006039292|12/12|4|0.0002065189|12/12|
|900 pre 副|12|0.0007773563|11/12|5|0.0002049655|11/12|

全24単位で7候補中のB最大差が1e−6超。記録のあるGも9/9で上限超過。194001・900pre・層5のみ記録q=3（採用）からCPU q=0（stay）に変化。記録qに固定した旧CPU G判定は9/9一致したがlossの再現条件を満たさない。主対象で勝者・採否が一致してもゲートは緩和しない。数値非再現からGPU誤更新、guardの有害性、F全体の可否を推論できない。

|seed|時点|実G数|記録採用/4|CPU自前q採用/4|
|---|---:|---:|---:|---:|
|194001|900|2|2|1|
|194002|900|1|0|0|
|194003|900|2|1|1|
|194001|3600|1|0|0|
|194002|3600|2|1|1|
|194003|3600|1|0|0|

[単位表](units.csv) のG空欄は記録stay。候補列は全件で保存ix/targetsと親からのみ復元し、三値合法性、方向、記録勝者の変更、分割、各P/B/GのIDハッシュを照合。旧CPU F.linear、FP32 CE。BF16感度経路は使わない。完全な検査1回のBは168 forward、Gは自前8対と記録q補足1対の18 forward。別に初回実行は2単位目で停止（B14、G2 forward）。いずれも共通512の評価は0。

## 障害と検算
Vast再取得禁止の範囲が明確になり、既存バックアップと正規train IDXのみ使用。原本は非公開。初回再開で凍結audit.pyの記録処理がCPU stayと記録G有りの長さ差で例外を出した。判定はこの不一致で既にSTOP。diagnose.py は同じ合格式を維持し、記録qの旧Gも照合して全24件を記録する診断専用版。介入経路を無効化した。recheck.py で元記録から絶対差、tie、採否と全件判定を別算術で検算した。非公開gate.json SHA256 は 38478cd26a2c9f0b24f80e2221507e263cfb56fe674cb9519a71c90789ce7b89。

CPU制限は各実行で4GiBの仮想メモリ上限、単一スレッド、CPU時間上限を使用。[計測](meter.txt) はコマンド先頭、wait状態、user+system秒、peak KiB、wall秒。依存導入13.582秒、復元2試行1.164秒、ビルド・IDX 0.806秒、凍結入口4.928秒、診断2試行6.730秒、別検算0.071秒。再開計27.282 CPU秒、初回計測0.524秒と合算27.806秒。初回予備作業の保守上限込み40 CPU秒未満（計測対象の数値処理・復元・導入）。最大586128 KiB。転送待ちとGitHub操作は別。復元台帳の空行と診断用プロセスの上限設定の修正は採点前。GPU・公式val/test・D2・Q・Vsel評価、学習、候補探索、E199なし。

## 再現
Python 3.12、NumPy 2.3.5、torch 2.16.0+cpu、g++。新しい空の作業ディレクトリで実行する。outer/に非公開の E194-source.tar.gz と E194-69477889-{preflight,194001-F,194002-FP,194003-F,194003-SP-audit-L1}-backup.tar を置く。E194/results/run-69477889 の outer.sha256、inner.sha256、payload.sha256 は e2aecb2886a9715f88f309876dfb90fceef550dd から作業直下に置く。SRCをE198ディレクトリの絶対パスとする。

```bash
set -e
ulimit -v 4194304
ulimit -t 20
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir work report
cp "$SRC"/{audit.py,plan.json,expected.json,FROZEN.sha256,PREREG.md} work/
(cd work && sha256sum -c FROZEN.sha256)
cp work/{plan.json,expected.json} report/
cp "$SRC"/resume/{diagnose.py,recheck.py} report/
python3 "$SRC"/resume/restore198.py
(cd E194 && sha256sum -c SHA256SUMS && bash build.sh cpu && bash inputs.sh)
python3 report/diagnose.py run
python3 report/recheck.py
cmp report/units.csv "$SRC"/resume/units.csv
```

