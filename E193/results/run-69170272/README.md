# E193 • 69170272 • mssfj

**24/24 完走。事前規則の選択は S。** 運用記録は `AWAITING_BILLING_VERIFICATION`。親Dotは1月2日02:10 JST頃にGPU停止とディスクのみ $0.028/h を確認。削除と請求終了は別途照合する。以下は復元時点の計算結果。

|方式|最終D精度 %|最終D CE|対R0 pp|対R0 CE|正のseed|75→100%C pp|
|---|---:|---:|---:|---:|---:|---:|
|R0|88.7288|0.448846|—|—|—|+0.3784|
|RA|90.7104|0.339752|+1.9816|−0.109094|6/6|+0.2523|
|RB|90.9180|0.317217|+2.1891|−0.131629|6/6|−0.3296|
|S|91.3452|0.307363|+2.6164|−0.141483|6/6|+0.2279|

[事前登録 §3](../../../E192/DEBATE_E193.md)の同一seed対応差、6 seed等重み。主比較RA、追加比較RBとSは各々対R0で≥0.50pp、5以上正、平均CE差<0を満たす。RB−RAは+0.2075pp・4/6正で追加優先条件を満たさず、S−RAは+0.6348pp・6/6正・CE−0.032390で同条件（≥0.20pp、5以上正、CE≤0）を満たす。多重比較を含む進行基準であり、有意性の保証はない。後半増分≥0.20ppのR0、RA、Sは収束未判定。共通102N（71,808試行）は副比較で、判定には使わない。

## 証跡と検証範囲

- [固定ソース](https://github.com/mssfj/tdt/tree/07028fb1238fa1b685f74ebc27422b384b9e2e54/E193)＋[運用監査](operational-audit.md)・[差分](operational.patch)（05a20a17e1fea2f7567bb28c8aab4cab97921f06）。新ホストで再校正。元の課金起点を維持し、準備完了から校正2時間の運用例外。rental.jsonは監査記録のSHAと一致。実行記録のPython 13ファイルを固定版・差分と照合。CUDAバイナリはハッシュ記録のみ。
- [原本一覧](manifest.json) は非公開Libraryの17本 E193-69170272-*-backup.tar と26組の内側tar.gz・sidecarを対応付ける。内側合計759,670,596 bytes。全sidecar一致。[復元後一覧](restored.json)は3,104ファイルの復元時SHA256。[固定verify.py](../../verify.py)で凍結3,053件とreport SHAを照合。大容量原本はgitに含めない。Releaseへの転送・再取得はこのコミット時点で未実施。外部保管先は上記Library。
- RTX 5060 Ti、校正193099・84,480試行、C=4317.962436秒、壁時計4341.765684秒。CPU/CUDA fixture 16層×6遷移がバイト一致。R0照合は各段階16件、RB 768/768一致、65.471484→45.915327秒でlazy採用。個別照合トレースは保存されていないためゲート集計と実装・完了条件を照合した。GPU再実行なし。
- 終端99.98117～99.99829%C。Sの30Nは全6親でR0とファイル単位で一致。prefix実費計6342.826953秒をSにも計上、実行は一度。全本番1,846,336実試行。総worker秒102587.532736は課金総時間と異なる。
- 固定train分割とD/Q非重複、train SHA、同じ試行での枝間標本ハッシュ一致を確認。固定実装では全完走・凍結後にD/Qを読み出す。全試行の生標本IDは保存されていない。既存logitsと検証済みtrainラベルからD 168点、Q 96候補を再計算。学習・追加forwardなし。順位・採否、解禁、16層巡回、更新後重みdigest、評価点の費用境界をログから再検証。ログにない未採用候補のforwardは再生成していない。

## 表

[seed別終端](endpoints.csv) ・ [全曲線](curves.csv) ・ [Q](Q.csv) ・ [対応差](pairs.csv) ・ [範囲と判定](gates.csv) ・ [計測](timing.csv) ・ [設定と原報告](records/report.json) ・ [再生記録](replay.log)

[全体](phase.csv) ・ [層](layer.csv) ・ [seed別](seed_phase.csv) ・ [seed×層](seed_layer.csv)。以下の診断は事後の記述集計。wholeは実行区間、commonは同区間の102Nまで、lateは75%C完了点の次から最終まで、post30は切替後、common_post30は切替後から102Nまで。Sは30N以降のみ集計し、0～30NはR0のshared30を参照。窓は重複するので合算しない。時間・候補数は合計、率は試行数重み、密度は非ゼロ数/重み数。editは編集モード、physicalは供給物理辺、topは代表候補数、flipは±間の直接反転、reverseは同じ座標で直前の採択を取り消す更新、reflipは両者の積集合。更新履歴は窓をまたいで保持する。

RAのCE首位棄却119,500件中、別Top4候補にA採択可能あり96,653件、なし22,847件。lateは25,319件と5,236件。RB-lazyおよびS切替後は非首位のA未評価をunknown_Aに数え、代替可否はreject_alt_unknownに計上。Qは終端直後の仮想1試行で、学習の更新に含めない。

## 再現

Python 3.12、NumPy 2.3.5、CPU版torch 2.16.0。リポジトリの本ディレクトリを絶対パスRにし、新しい作業ディレクトリのouter/に17本を置く。内側と復元先は空から始める。固定版verify.pyは上記ソースを使用。

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
mkdir report
python3 "$R/check_assets.py" outer
python3 "$R/restore.py"
python3 "$R/check_assets.py" outer raw
python3 "$R/../../verify.py" raw
curl -fsSL https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz | gzip -dc >labels
python3 "$R/diagnostics.py"
```

release.shは認証済み運用者用の転送補助。対象commitを指定し、ドラフトへの添付を再取得してSHAを確認する。公開状態と対象リポジトリを事前確認し、既存Releaseに重ねて実行しない。

