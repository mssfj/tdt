# E168-CV-racing-20261230
同じdev基点の新規作業コピーでこのディレクトリから実行する。出力先resultsは空にする。CPとrawは成果物に含めない。実行記録はgpu.log、resume.log、各開始終了時刻と終了コード、results内の停止情報を参照。cpu.logはテストimport修正前、cpu2.logは修正後。

```bash
mkdir -p /tmp/e168cp results
export PYTHONPATH=../tdt_mnist PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
/venv/main/bin/python restore.py
CUDA_VISIBLE_DEVICES='' /venv/main/bin/python test_race.py
```

初回run.pyは候補不足で停止した。今回の再開専用のresume.pyは完了分をスキップする。新規再現は空のresultsで上記設定後に `timeout -k 5s 1760s /venv/main/bin/python replay.py` を使う。結果再集計は既存summary.csvのない別コピーでreport.pyを使用。時間情報は今回の実行専用。manifest.jsonのptはE157入力SHA、各単位のids.jsonのparentはコード列とスケールのSHA。IDは0始まり、P/C/AはMNIST原番号、orderとgroupsはP内位置、候補はedgesの配列位置。oracle.csvのP/Aは正解数差、Pce/Aceは平均CE減少、方式名に標本数を付けた列は固定辺の設計分散。
