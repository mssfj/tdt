# E174 CPU探索

[事前固定](https://github.com/mssfj/tdt/commit/46efbddaa89d008dc80baec700484c75624ef8b4) と [提出固定](https://github.com/mssfj/tdt/commit/961132a7473fc280baafceb336cf55e7fc0c56f9)。E173既知Aを開く前に全候補を固定した。E173合計は既知。Carbon案の要約、旧実験との差と批評はPROTOCOL.mdに記載。

## 解釈

Crossは全256遷移から16物理辺を選ぶ。予測純救済で同点ならマージン改善和、さらに同点ならID。Countは同点IDのみ、Marginはマージン和のみ。Shuffleは符号別応答の例対応を崩し、元マージンと変位は保持する。Uniformは全128物理辺の一様16本と両符号一様。IDplus、IDminus、HighSはE173混成128遷移に限るため参考値。FairSは全範囲。

5条件を通過したが、FairSとの差5件は全てseed1で、層13の寄与が4件。seed2ではFairSと同数。Margin単独はseed2でCrossを上回る。例別予測dのゼロ率は1179135/1179648（99.9565%）、純救済合計ゼロは4147/4608（90.00%）。基準マージンと予測の厳密同点は各0。外挿は584892件。純救済の単独効果を断定できない。

選択後のP先頭64例×16本×18単位で、実変化37件中22件の方向が一致し予測変化は38件。d不一致31/18432。実変位注入と直接変更でd不一致0だがlogit最大差0.07419。P64対P256の通常変更d不一致0。全候補や他の親で一致する保証はない。

1単位平均で親trace等7.29 ms、Cross追加39.73 ms（層1/7/13の平均63.96/37.95/17.27 ms）、追加suffix計288回。直接16本の通常forwardはP256で58.12 ms、P64で34.25 ms。直接変更は選択済みの16本の測定のみで、256本からの選抜ではない。各単発計測、同時間学習やGPU速度は未検証。CPU実測枠33.26秒には初回親パス不足停止8.63秒も含む。E173の親を参照してルール変更なしで最初から再開した。

次の確認案は独立親と未使用の監査標本を先に確保し、Cross、Margin、Count、FairS、全範囲一様、Shuffleを固定して層別・親別の差と実時間を確認すること。現段階で継続学習への採用は決めない。

## 再現

E173のREADMEに従い既存のCPU環境、MNIST、親を準備する。実測はPython 3.12、PyTorch 2.9.1 CPU、NumPy 2.3.5。新しい兄弟フォルダで実行する。

```bash
mkdir ../e174-replay
cp cpu.py test.py PROTOCOL.md ../e174-replay/
cd ../e174-replay
ln -s ../E173-transfer-20261230/parents parents
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test.py
python cpu.py freeze
# 提出の固定後
python cpu.py evaluate
```

choices.gz と pred.gz はgzip展開後np.load。単位はE173順。choicesの行はCross、Margin、Count、FairS、IDplus、IDminus、HighS、Shuffle 1000件、Uniform 1000件。loss.npyも同順。predは全候補の予測dとマージン和gain、受け手順のdelta、負正交互の応答傾きtable、p64は予測・直接・注入・P256先頭の順。時間は秒単位でdiagnostics.jsonに記載。
