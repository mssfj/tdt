# mssfj TDT-v8 E196-A / 2027-01-02
**P/MともGate A未達、Gate B進行不可。拡張STOP。** [重複照合](HISTORY.md)、[事前登録](PREREG.md) a191e657f4d978e41bf851e85e274412ad9d4f29、[確認固定](LOCK.md) d7dddece397c9a75d9cad34197cae23e53ff2b6e、[Q開封前の128ファイル](frozen.json) 7fff5783562419113fe67d2fb48e9957a8dab7cb。独立32 seed×2課題。確認960行に欠測なし。開発とストレス352行は判定から除外。

## 確認結果
[全群の算術平均](means.csv) のQ損失。低い方が良い。各方式は共通読出し適合後、F nativeのみ再適合前。前段0.12 CPU秒＋共通128読出し試行。総CPUは読出しや最後の試行の実費で異なる。

|方式|回帰MSE|次token CE|総CPU ms 回帰/CE|
|---|---:|---:|---:|
|P 固定三値頭|2.11131|2.04733|137.6 / 153.5|
|M 実活性Gram|1.74469|2.05916|140.5 / 156.2|
|I 固定|2.70142|2.06024|16.3 / 34.5|
|Iextra|2.62319|2.05839|136.0 / 155.7|
|Pπ|3.19015|2.05365|138.8 / 153.1|
|Mπ|3.02629|2.06543|140.4 / 157.0|
|N 等時ランダム|2.00482|2.04905|140.2 / 159.2|
|F E71型|1.62746|2.03950|136.1 / 156.3|
|F native|1.59263|2.04560|同一走行|

[16比較](tests.csv)の改善率は1−exp(−平均D)、下限はD単位。回帰対IはP 22.94%、M 33.08%、各πにも優位。しかし対NはP −8.32%、M +5.93%で補正下限−.22113、−.10882。CE対IのPは+0.634%で下限+.000189でも1%未満。Mは+0.062%。CE対NはP +0.084%、M −0.491%。Fに対する非劣も両課題とも両方式未達。固定頭による回帰改善だけでは共通の層局所則として採用できない。BP+STE、長期、深層を比較していない。

等候補256代替では回帰Q P/M/N/F=2.5293/1.9011/2.4313/1.7948、CE=2.0524/2.0661/2.0516/2.0410。Fの提案とguard費用は別。開発XORはI 1.3908、P .9618、M .7668。全ラベル異種ストレスでMとMπの平均Qはともに2.35755。中心化教師Gramが置換で変化しない条件であり、大語彙への外挿は保留。開発更新数一致Nは16中1件で時間上限に達し目標未達のまま掲載。開発Iextraの時間処理は[固定記録](LOCK.md)参照。

## 費用・検算
開発41.60、確認訓練93.91、Q監査17.86、集計.87、完了検算131.93 CPU秒、計286.17秒。先行の照合失敗・転送・資料作成は別。完了検算RSS 81972 KiB。実測時刻は各ログ。開発の追加メモリ推定は[lock](lock.json)、RSSは累積ピークで独立方式別ピークではない。先行verify.pyはdev/0-196000 time_P traceでtupleと保存listの型差により中断。verify_saved.pyは比較時のJSON正規化のみ追加。[検算](verification.log)で全1312行の保存試行数による更新再生、別式のA/QとF native損失、100000対応bootstrapの全16下限・ゲート一致。訓練の採り直し、Q再生成なし。

## 原本と再現
GitHub内のraw.b64.aa〜afとLibrary E196-A-raw.tar.gzは同じ2070489 bytes。再取得して[384ファイル](manifest.sha256)を照合。以下をこのディレクトリで実行。検算は保存Qを使用。

    cat raw.b64.a{a,b,c,d,e,f} | base64 -d > E196-A-raw.tar.gz
    echo 'ffc673555dd2665614153437fef0788429bf0d52d114dbedce67a9fe620b6d0e  E196-A-raw.tar.gz' | sha256sum -c -
    mkdir replay
    tar xzf E196-A-raw.tar.gz -C replay
    (cd replay && sha256sum -c manifest.sha256 && bash verification.sh)

全件表のみなら cat all.b64.a{a,b,c,d} | base64 -d | gzip -dc > all.csv 。t=0回帰、1 CE、2 XOR、3異種。time主、count等候補、match開発N（接尾辞は目標方式）。steps試行、attempts非stay枠、changes変更試行、rc読出し変更、objectiveは提案・選抜等を含む更新計算CPU秒。各jsonは全遷移、npzは入力/教師/初期等、auditは局所と最終損失。

新規再現は別空作業先にpy/shのみをコピーし、登録環境で開発のみcore_dev.pyをcore.pyとして bash run.sh dev、元のcore.pyに戻しlockの予算内を確認して bash run.sh fit、frozen.json固定後 bash run.sh audit、bash run.sh report、bash verification.sh。時刻依存の試行数は変わる。保存結果の厳密再生には前記replayを使用。
