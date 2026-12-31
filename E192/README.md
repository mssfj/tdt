# E192 成熟親からの等CPU・等試行比較

**RAとRBが全4条件を通過。両方式を0Nからの確認候補に残し、事前規則に従ってRAを優先する。** RBは等CPUでRAより平均+0.19531pp、CE差−0.006497。親ごとの精度差は+0.36621、−0.19531、+0.41504ppで、RB優先に必要な全3親で正の条件を満たさなかった。0Nからの確認実験は未実行。

|ゲート|比較|RA 精度差pp|RA CE差|RB 精度差pp|RB CE差|
|---|---|---:|---:|---:|---:|
|A|1024試行で対R0|+0.59408|−0.043546|+0.81787|−0.053146|
|B|等CPUで対R0|+0.56559|−0.042987|+0.76090|−0.049484|
|C|等CPUで対凍結親|+0.48421|−0.045224|+0.67952|−0.051722|
|D|1024−128試行|+0.41504|−0.032711|+0.55339|−0.040072|

精度差はD'4096の100×正解数差/4096。CEは左−右。ゲートDは平均精度差のみで判定。A/B/Cは両方式とも全親で正。DでRAのseed 2は−0.02441ppだった。各反復の全値は [paired.csv](paired.csv)、親内平均は [parents.csv](parents.csv)、主判定は [result.json](result.json)。

|等CPU比較 pp|seed 0|seed 1|seed 2|
|---|---:|---:|---:|
|RA−R0|+0.23193|+0.90332|+0.56152|
|RB−R0|+0.59814|+0.70801|+0.97656|
|RA−親|+0.69580|+0.68359|+0.07324|
|RB−親|+1.06201|+0.48828|+0.48828|

D'平均精度は凍結親88.6963%、等CPUでR0 88.6149%、RA 89.1805%、RB 89.3758%。校正比による固定近似点の対R0はRA +0.53304pp、RB +0.77718pp。等採択数ではRA +0.68766pp、RB +0.78939pp。両補助比較を主判定に用いていない。

## 採否と共通状態監査

各方式6144試行に対する採択数はR0 5902（96.06%）、RA 4727（76.94%）、RB 4234（68.91%）。符号反転数は5798、4649、4156。同一辺の逆更新は117、76、51。主試行に候補不足なし。各層と区間の集計は [layers.csv](layers.csv)、[intervals.csv](intervals.csv) を参照。

Q'は16試行ごとで計1152状態、4608候補。全候補の平均は対stay −0.01134pp。対R0の首位差はRAが採否前+0.00992pp、採否後+0.00932pp、RBが+0.01051pp、+0.01195pp。一方、採否後の対stayはR0 −0.01322pp、RA −0.00390pp、RB −0.00127pp。Q'の局所差とD'の累積差は対象が異なる。順位、採択率、分岐後の候補供給、反転数のどれが原因かを単独で特定できない。

## 予算と完了確認

測定CPU合計1704.074秒（0.473354 core-hours、検証含む）。配布用アーカイブを別ディレクトリに復元し、追加2.759秒で再集計した。合算1706.833秒（0.47412 core-hours、上限1）。D' 17.074秒、通常forward 2304回。Q' 226.762秒、通常33408回、suffix 1152回。共通状態監査は縮小なし。独立テスト5件に合格。配布物から再集計した全CSVと判定JSONはバイト単位で一致。OS観測の本実験ピークRSS 675356 KiB。

## 計算量と検証

18枝すべてが1024試行を完了。初期校正の純CPU単価はR0 46.507、RA 46.956、RB 53.097 ms。共通C=47.623062608 CPU秒。校正比の固定補助点は順に1024、1008、896試行。主点は各枝で実測Cの98.657～99.706%（規定95～100%）。R0は1024または1040、RAは1008～1040、RBは880または912試行。1024時点で未到達だった枝は最大1056試行まで延長した。CPU時間は方式・親ごとに揺れるため、主点は許容幅付きの予算内比較。

|方式|延長込み試行|純CPU秒|wall秒|full回数|suffix回数|延べ例数|
|---|---:|---:|---:|---:|---:|---:|
|R0|6256|288.277|288.455|31280|6256|14,413,824|
|RA|6240|288.279|288.385|31200|6240|14,376,960|
|RB|6144|321.183|321.492|36864|6144|15,728,640|

- E191のRB全768試行に対し、通常版とlazyの合法供給・score・全B順位・首位・A採否・更新・履歴・状態が一致。両方式でBのstayは不要。通常版56.915秒、lazy版43.393秒（23.76%減）、照合全体105.293秒で上限180秒を満たし、lazy採用。R0は元trialの別軌道と全6256件が一致。参照軌道のみの照合は289.195秒。診断ログ整形等4.408秒、チェックポイントと履歴の保存23.022秒。純計測外の待ち時間等を含む総費用は累積値を参照。
- E188親の再構成43.436秒、校正56.793秒。校正時の全体見積もり2521.97秒。全軌道終了と保存までの累積1432.653秒。CPU上限3600秒。D'とQ'には親ごとにそれぞれ144～145、385～386、396～397回の過去学習抽出履歴がある。新規のD'/Q'は分岐後のA/Bからのみ隔離した。独立単位は3親で、各親2反復を平均後、親を等重みで集計。二方式の多重比較がある。成熟親での探索であり、真の汎化、収束、BP+STE超え、LLMでの効果を主張しない。

## 参照と再現手順

事前登録 [E191/DEBATE_E192.md §3](../E191/DEBATE_E192.md) と [実装上の固定事項](PROTOCOL.md) を参照。Codex作業セッションのシェルから各スクリプトを実行した。Python 3.12、NumPy 2.3.5、PyTorch 2.16.0+cpu、g++。GPUレンタル・val/test評価なし。E188-69089235-FINAL.tar.gz（SHA256 75ed6af5a4bc3e5635da815f6ea11b17900b332c3ea98e83d1605856009040dd）の展開先をROOTに指定する。E188の参照ソース7件がdevの事前登録コミットと一致した。E191/audit.pyおよびE191/run.py（ここではprevious.py）のSHA256を照合し、E191のdesignと全6組の軌道をfetch.shで取得した。ref/SHA256SUMSの配布元は同コミットのE191。各枝初期のコード、固定scale、履歴、拒否状態、モード、digest、曝露回数、初期・best・lastの通常forwardを再構成した。

完全実行には空の作業コピーを使う。run.pyは実測時間を用いるので別環境では校正値と費用終端が変動し得る。実験時間の上限や検証に失敗した実行では公開済みの結果を流用しない。シェルの終了状態と完了ファイルを検証する。

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
export ROOT=/workspace/shared/e188-final-69089235/verified
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
bash inputs.sh
bash build.sh "$ROOT"
mkdir -p ref
cp E191.sha256 ref/SHA256SUMS
grep -E '  (audit|run).py' ref/SHA256SUMS | sed 's/run.py/previous.py/' | sha256sum -c -
bash fetch.sh
python audit.py
python engine.py
python run.py
python seal.py
python report.py
python test.py
```

配布した結果の再集計には、同じソースと環境で以下を実行する。report.pyはMNISTの学習ラベルとNumPyのみを必要とする。test.pyはビルド済みの修正版通常forwardも使用する。配布時点の費用記録を保持するため別コピーで行う。

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
bash inputs.sh
for name in design trajectories predictions; do
    cat "$name".tgz.part* | tar xzf -
done
python report.py
```

## 配布物の読み方

- designはplan.json（元ID、層順、pool乱数とIDハッシュ）、親ごとのコードと過去train曝露回数、親照合記録。名前の数値はseedと反復の順で、どちらも0始まり。
- trajectoriesは全ログと16試行ごとのコード。logのrowsは候補ID、Top4座標、順位、採否、選定に使ったd/gとCE、更新先、状態・pool・全scoreハッシュを含む。省略した計算の値は欠測のまま。供給は親コードと受理ログ、planの乱数から再現できる。blocksに履歴・モード・時刻・forward数、statesに対応するコードを収録。
- predictionsはD/Qの各例の予測クラスと負の真クラス対数確率、seal.jsonに各ファイルと元logitsのハッシュ。Dの行順はpointsの記載順。Qの各監査点はstay、続いてpick順。予測記録は全軌道終了後に作成。事後に予測ファイルのハッシュを照合してから指標を算出。
- D.csvとDmean.csvは評価点別の精度、CE、親からの変化。paired.csv、parents.csv、overall.csvは各反復、親平均、全親平均。WCは比較先で誤りから正解、CWは逆、both_rightとboth_wrongは共通正解・共通誤り。costは実測主点、approxは校正比からの固定補助点、matchedは等採択数。
- intervals.csv、layers.csvは採択、反転、0開閉、undo、reflipと密度。updates.csvは主試行終了時まで。Qall.csv、Qleaders.csv、Qdiff.csvに全候補、各首位、首位間差。QmeanとQpairedは各親・反復の共通状態監査を等重みで集計。Qrejectedは採否別に分けた条件付きプールの記述値で、主判定には不使用。
- endpoints.csv、blocks.csvは純CPU時間、wall秒、full/suffix回数と例数。fullは256件、suffixは1024件の部分forwardで、例数合計は計算量の等価性を表さない。prep、lazy、calibration、training、seal、analysis_cost、costの各JSONに費用記録。累積値を重複加算しない。導入・コード作成・成果物の圧縮と転送は実験費用外。

