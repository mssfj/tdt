# TDT-v7 / E160

2026-11-12追加：[E166：出力誤差駆動型・全層探索・逐次補償のMNIST学習（実装と単体テスト、学習結果は未実施）](E166/README.md)。E165までのv7系マージン／感度方式との条件差に注意。

2026-11-07追加：[E165：E164マージン32辺と感度方式の各1時間CPU比較](E165/report.md)。終端検証精度の2seed平均は86.19%対88.49%。GPU E160やE71の再現実験とは区別する。

**最新の再開結果：[E160追加実験報告](E160_RESUMED_20261007.md)**。
初回の経緯は[2026-10-07 引き継ぎ書](HANDOFF_E160_20261007.md)。
[当初の実験依頼全文](E160_ORIGINAL_REQUEST_JA.md)、[実行結果の技術報告](technical_report_ja_E160.md)。
継続指示によりH2費用監査・k2/λ0補助診断を追加。実行状態と予算は最新報告を参照する。

「出力誤差→経路・受け手→有限三値遷移→後段出力変化」の初回実験。
v6のコード・結果は変更しない。[仕様確認](implementation_review_ja.md)、[凍結プロトコル](E160_PROTOCOL.md)。

依存関係は既存のtorch/torchvision/numpy。リポジトリルートから実行する。
新しい環境で依存関係を導入する場合は tdt_mnist/pyproject.toml を参照。
MNISTは既存 tdt_mnist/data/MNIST/raw を使い、自動ダウンロードしない。

```bash
export PYTHONPATH=tdt_mnist
python -m unittest v7.test_v7 -v
python -m v7.cli smoke --config tdt_mnist/v7/configs/cpu_smoke.json --out tdt_mnist/results/v7-e160/cpu-smoke
python -m v7.cli smoke --config tdt_mnist/v7/configs/smoke.json --out tdt_mnist/results/v7-e160/gpu-smoke
python -m v7.cli diagnose --config tdt_mnist/v7/configs/development.json --out tdt_mnist/results/v7-e160/development
python -m v7.cli diagnose --config tdt_mnist/v7/configs/main.json --out tdt_mnist/results/v7-e160/diagnostic
python -m v7.cli train --config tdt_mnist/v7/configs/main.json --out tdt_mnist/results/v7-e160/training
python -m v7.cli pairs --config tdt_mnist/v7/configs/main.json --out tdt_mnist/results/v7-e160/pairs
python -m v7.cli reuse --config tdt_mnist/v7/configs/main.json --out tdt_mnist/results/v7-e160/reuse
python -m v7.verify tdt_mnist/results/v7-e160/diagnostic tdt_mnist/results/v7-e160/training tdt_mnist/results/v7-e160/pairs
python -m v7.cli aggregate --inputs tdt_mnist/results/v7-e160/diagnostic tdt_mnist/results/v7-e160/training tdt_mnist/results/v7-e160/pairs --out tdt_mnist/results/v7-e160/aggregate.json
python -m v7.report --root tdt_mnist/results/v7-e160 --out doc/tdt-v7/evidence
```

既に存在するoutは上書きしない。これらのコマンドは順番に実行する。
上記は初回のコマンド一覧であり、完了済み実験を一括再実行する指示ではない。
今回の環境では初回生結果がなく、`v7.recover` で親とIDをhash照合して再生成した。
H2は `configs/reuse-resumed.json`、補助診断は `configs/aux-k2.json` と
`configs/aux-lambda0.json` を使用する。再開証跡の集計は次のコマンドで行う。

```bash
PYTHONPATH=tdt_mnist python -m v7.continuation_report
```

`evidence/resumed/` へ書き出し、初回の `evidence/summary.json` を保持する。
GPUコマンドは同じgpu_budget.jsonの累積壁時計3600秒を共有する。oracle・準備・I/Oも課金する保守的な定義。
ユーザーの追加指示により、実施済み実験の再生成分だけは `regeneration_budget.json` へ別計上する。
実行後はSTATUS.jsonを確認し、failed/incompleteを完了として扱わない。
run.log/failure.txtは失敗時も残す。SIGKILL等でlockが残った場合は実行PIDと消費時間を確認してから解除する。
途中再開は新しいoutに明示再実行する。学習途中の壁時計を継ぎ足すCLIは未実装で、latest.ptは調査・別の事前登録親として利用する。

学習済み親を使用するには既存の[復元手順](../experiment_archive_parts/README.md)と[結果アーカイブ](../repository_archive/README.md)に従い、必要な実験のみ復元する。
ZIP内の由来を確認し、manifestのhashと照合してから下記のcheckpoints指定をconfigへ追加する。

```json
{
  "checkpoints": {
    "0": {"path": "archive/extracted/EXPERIMENT/path/to/last.pt", "sha256": "VERIFIED_SHA256", "stage": "late"}
  },
  "parent_seeds": [0]
}
```

CPUは単体テスト・実モデルsmokeを支持する。S/通常nestedの忠実な比較には既存CUDAエンジンが必要。
CPU診断ではSを別方式で代用せず欠測とする。学習CLIはCUDAなしなら理由を記録して停止する。

生成APIはPのみを受け取る。audit.pyは生成器からimportされない。監査oracleは候補提出とS選定の保存後に実行する。
共通プールのOとPは同一スコア。O/Pの相違は独立生成パネルの受け手選択のみ。
`meter.seconds`は同期付きの排他的な内訳（子区間を重複加算しない）。F/Oの表共有費用を二重課金しない。
F/O/Pの独立運用費用には共有trace/受け手選択費用も加算する。common_pool_diagnosticは運用探索削減と分離。
CUDA Graph準備は秒数に含むが、内部warmup/captureのforward回数は実行時カウンタに含まれない。層別回数は主に実運用とoracleの会計。
最終評価費用も終端run秒数に含み、180秒超過を保存する。
