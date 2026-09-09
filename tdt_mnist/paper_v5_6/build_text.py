"""Build v5.6 text from saved E8 multifire results; no learning or test evaluation."""
from pathlib import Path
import csv,json,hashlib,statistics as st,itertools,math
ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'tdt_mnist/results/e8-multifire-3000-20260909'
OUT=ROOT/'doc/TDT-v5.6_離散状態遷移学習理論.txt'
OLD=ROOT/'doc/TDT-v5.5.1_離散状態遷移学習理論.txt'
def read(name):
 with (R/name).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((R/'artifacts_sha256.json').read_text())
for name,h in manifest.items():assert sha(R/name)==h,name
records=read('per_seed.csv');agg=read('aggregate.csv');pairs=read('paired_effects.csv');p8=read('paired_effects_vs_k8.csv');hist=read('firing_distribution_per_seed.csv');interval=read('interval_fires.csv')
assert len(records)==54 and len(agg)==18 and len(interval)==135000 and len(pairs)==45 and len(p8)==18
lookup={(int(r['block_size']),int(r['max_fires']),int(r['seed'])):r for r in records}
conditions=sorted({(b,k) for b,k,s in lookup})
for a in agg:
 b,k=int(a['block_size']),int(a['max_fires']); rs=[lookup[b,k,s] for s in [0,1,2]]
 for metric in ['test_accuracy','val_accuracy','val_loss','mean_fires','total_fires','full_k_fraction']:
  vals=[float(x[metric]) for x in rs]
  assert abs(st.mean(vals)-float(a[metric+'_mean']))<1e-12
  assert abs(st.stdev(vals)-float(a[metric+'_sample_sd']))<1e-12
byrun={}
for row in interval:byrun.setdefault((int(row['block_size']),int(row['max_fires']),int(row['seed'])),[]).append(row)
for key,rows in byrun.items():
 assert len(rows)==3000 and [int(x['step']) for x in rows]==list(range(1,3001))
 assert all(0<=int(x['fires'])<=key[1] for x in rows)
 assert sum(int(x['fires']) for x in rows)==int(lookup[key]['total_fires'])
source_old=json.loads((R/'before_k16_64_extension/artifacts_sha256.json').read_text())
for name,h in source_old.items():
 if name.startswith('runs/'):assert sha(R/name)==h,name
parts=[]
def p(s=''):parts.append(s+'\n\n')
def table(headers,rows):p('\n'.join([' | '.join(headers)]+[' | '.join(map(str,row)) for row in rows]))
def ms(a,key,factor=1,digits=3):return f"{factor*float(a[key+'_mean']):.{digits}f} ± {factor*float(a[key+'_sample_sd']):.{digits}f}"
p('# TDT-v5.6 離散状態遷移学習理論')
p('E8追試：同一候補評価予算における複数同時発火\n実験結果統合版・2026年9月9日\n形式：UTF-8テキスト。PDFは作成しない。')
p('本版の冒頭に、v5.5.1以後のE8追試45 runと既存E8対照9 runを統合する。後半にv5.5.1の全文テキストを原文のまま継承する。旧版内の「今回」「終了」「未検証」は各版の執筆時点の記録であり、現在の実行指示ではない。本版作成は保存済み記録の集計・照合のみで、新たな学習やtest再評価を伴わない。')
p('## 読み始める位置と目次')
p('概要は「1. 更新した結論」、正確な更新規則は「3. 有効候補の選別と同時適用」、結果は「4〜8」、解釈は「9」、制約は「10」を参照する。従来の理論・E1〜E20・CUDA Graph最適化は末尾の「付録B：v5.5.1全文」を参照する。v5.6はCPU・浅い2線形層・A32の実験であり、v5.4/v5.5の残差構造・A8・GPUの実験と混同しない。')
p('1. 更新した結論\n2. 実験行列・固定条件・計算予算\n3. 有効候補の選別と同時適用\n4. 全18条件の最終精度・損失・対応差\n5. 区間別発火数・上限到達率・分布\n6. 学習途中の変化\n7. k=8およびk=32との比較\n8. 全54 run記録の個別結果\n9. 観測から分かったことと未検証仮説\n10. 解釈の制約とv5.5.1からの更新範囲\n11. 検証・成果物・再現性\n付録A：原稿生成時の出典ハッシュ\n付録B：v5.5.1全文テキスト（歴史的原記録）')
p('## 1. 更新した結論')
p('・最大同時発火数kを1から2/4/8へ増やした27 runは、全seedで対応するE8 k=1よりtest精度が高かった。\n・続いてb=128/256だけk=16/32/64へ拡張した18 runも、全seedで同じb・seedのk=8よりtest精度が高かった。\n・今回測定した条件の最高test平均はb=128・k=32の88.777±0.229%。これは探索範囲内の記述的最高値であり、最適kの保証ではない。\n・b=128のk=32→64は平均差−0.053ポイント、b=256では＋0.023ポイントで、小さく、単調な精度向上は確認できない。\n・k=64でも実発火数は平均b=128で16.331、b=256で31.976。64個発火した区間は0で、発火上限を増やすだけでは実更新数が増えない領域がある。\n・1区間の候補評価は全条件で64対＝128 forward相当。各run3,000区間＝384,000学習forward。前回27＋追加18＝45 runで17,280,000学習forward。\n・全135,000区間の実発火数を保存。k=1は既存E8の9 runの集計値を再利用し、再学習・test再評価はしていない。')
p('数値の±は原則3 seedの平均±標本標準偏差。精度差の単位はパーセントポイント（pt）。標本SDは信頼区間ではない。')
p('## 2. 実験行列・固定条件・計算予算')
table(['段階','b：摂動座標数','k：最大同時発火数','seed','run数','位置づけ'],[
['E8対照','64 / 128 / 256','1','0 / 1 / 2',9,'保存集計を再利用'],['第1段階','64 / 128 / 256','2 / 4 / 8','0 / 1 / 2',27,'新規学習'],['第2段階','128 / 256','16 / 32 / 64','0 / 1 / 2',18,'第1段階の結果確認後に追加した新規学習']])
p('合計18条件・54 run記録。そのうち45 runが今回系列の新規学習、9 runは歴史的対照。b=64のk=16/32/64、学習長6,000/12,000での複数発火は実施していない。各runは初期状態から独立に3,000区間実行した。')
table(['項目','固定内容'],[
['構造','90→1000→10、隠れReLU、バイアスなし、三値重み100,000個（2線形層）'],['重み・演算','INT8三値T、W_l=α_l T_l。活性化A32、重み復元・行列積・logits・交差エントロピーFP32。逆伝播・STE・潜在FP32学習重みなし'],['初期化','ゼロ率1/3、gain1、α_l=1/sqrt(fan-in×2/3)で固定'],['データ','MNIST train10,000 / validation1,000 / test10,000、data_seed0'],['前処理','画像/255→9×10適応平均プーリング→(x−0.1307)/0.3081'],['候補対','K=64、各候補batch128。同一対内は共通バッチ、対ごとに別のバッチ乱数'],['候補・票','区間内T/S固定、独立方向でb座標を同時摂動、損失差yから確率的三値票を生成'],['カウンタ','閾値8以上、C8容量±127、leak1、区間末に発火の有無にかかわらず全リセット'],['S更新','初期0.02、下限1e-5。区間内64個の|y|の上側中央値（昇順33番目）をEMA係数0.1で反映'],['乱数','重みseed0/1/2、候補・丸めGenerator seed+1、独立batch_seed=seed+100000'],['評価','初期と500区間ごとvalidation、事前指定の最終3,000区間でtest1回。oracle追加評価なし'],['実行','E8保存時のCPUコードを無変更で使用、各run threads1、最大12 worker'],['選択・停止','各段階の条件を実行前に固定し、実行中のtestで停止・調整しない。第2段階は第1段階の結果確認後に追加された探索']])
p('学習forward例数は384,000×128＝49,152,000/run。新規45 run全体では2,211,840,000例分の候補forward評価であり、重複を含む延べ数である。validation・testのforwardは別計上。同じ学習区間数・候補評価数を揃えた比較で、重み更新数、実時間、総FLOPs、消費電力まで一致させた比較ではない。')
p('## 3. 有効候補の選別と同時適用')
p('実行時コード：tdt_mnist/results/e8-multifire-3000-20260909/sources/train.py の candidate_pair、accumulate、select_actions、epoch。学習ソースはE8当時の保存版と同一。')
p('1. 区間の冒頭でb個の重み座標を重複なしに選ぶ。各測定で現在値に接続する辺を選び、独立な方向φから候補T+とT−を作る。合法な更新は−1↔0↔+1である。\n2. 同一ミニバッチでy=loss(T+)−loss(T−)を計算する。s_e=clip(−y φ_e/S,−1,1)に対し、確率|s_e|でsign(s_e)、残りは0という票を生成し、カウンタに足す。\n3. 64測定を終えた区間末に候補を判定する。辺を低い端点→高い端点に向け、現在値が低い端点ならdirection=+1、高い端点なら−1。support=direction×C_eとする。現在状態に接続し、support≥8の辺だけが有効候補となる。8ちょうども含む。\n4. 各辺のscore=support×S/max(その辺の測定回数,1)を計算する。Sは共通なので、区間内の順位は支持値÷測定回数で決まる。\n5. 同じ座標に2候補があるときは高スコアの1辺だけを残す。同点は低い辺インデックスを採用し、現在値0では0→−1が選ばれる。\n6. 異なる座標の候補をスコア降順に安定ソートし、上位k個まで選ぶ。同点では当該区間に無作為抽出された座標リストの順序を維持し、全体の座標番号順に並べ直さない。\n7. すべて同じ更新前状態を基準に一括適用する。有効候補座標数をnとすれば実発火数はmin(k,n)。候補不足を補うために閾値を下げたり、候補を追加測定したりしない。\n8. 選択後の集合損失を再評価して採否を決める処理はない。1辺ごとの逐次再評価もない。区間末に全証拠を破棄し、Sを更新する。')
p('例：支持12・測定64なら0.1875S、支持10・測定32なら0.3125Sなので後者が上位となる。閾値は支持の総量、順位は測定あたり支持の強さで決まる。このスコアは母集団損失の真の改善量、較正された確率、信頼区間ではない。')
p('## 4. 全18条件の最終精度・損失・対応差')
table(['b','k','test精度 %','validation精度 %','validation損失','test差 vs k1 (pt)'],[[a['block_size'],a['max_fires'],ms(a,'test_accuracy',100),ms(a,'val_accuracy',100),ms(a,'val_loss',digits=6),ms(a,'test_difference_pp')] for a in agg])
p('対照との差は各seedの差を作ってから平均と標本SDを計算した。k1の差0は定義上の値である。test精度の順位とvalidation損失の順位は異なる場合がある。')
p('## 5. 区間別発火数・上限到達率・分布')
p('「発火」は重みの隣接状態への遷移であり、ReLUの非ゼロ活性ではない。平均発火数は総遷移数/3,000、上限到達率は実発火数=kの区間数/3,000。以下の±は各runの平均発火数を3 seed間で集計したSDであり、1 run内の区間変動ではない。run内SDは個別結果とper_seed.csvに記録する。')
table(['b','k','平均実発火数/区間 ± seed SD','平均総遷移数 ± seed SD','k個発火した区間 %','全seedでの実発火数最大'],[[a['block_size'],a['max_fires'],ms(a,'mean_fires',digits=4),ms(a,'total_fires',digits=1),ms(a,'full_k_fraction',100,digits=3),max(int(lookup[int(a['block_size']),int(a['max_fires']),s]['max_observed_fires']) for s in [0,1,2])] for a in agg])
p('全区間の時系列はinterval_fires.csvにb/k/seed/step/fires/total_firesとして135,000行を保存。既存E8 k1の時系列はこのチェックアウトに存在しないため収録しない。k1は最大1発火なので、総発火数から0発火・1発火の件数だけは一意に復元できる。時系列の順序は復元していない。')
p('3 seed合計9,000区間における実発火数の度数分布（ゼロ件の値は省略）：')
for b,k in conditions:
 counts={n:sum(int(h['interval_count']) for h in hist if int(h['block_size'])==b and int(h['max_fires'])==k and int(h['fires'])==n) for n in range(k+1)}
 assert sum(counts.values())==9000
 p(f'b={b}, k={k}'+('［E8総発火数から復元］' if k==1 else '')+'\n'+', '.join(f'{n}個:{v}区間' for n,v in counts.items() if v))
p('## 6. 学習途中の変化')
p('validation精度の推移（%、3 seed平均）。新規学習15条件すべてを掲載。各時点は独立学習の追加runではなく、同一runの途中評価である。')
metrics={key:read('runs/b%d-k%d-seed%d/metrics.csv'%key) for key in byrun}
table(['b','k','500区間','1000区間','1500区間','2000区間','2500区間','3000区間'],[[b,k]+[f"{100*st.mean(float(next(x for x in metrics[b,k,s] if int(x['step'])==step)['val_accuracy']) for s in [0,1,2]):.3f}" for step in [500,1000,1500,2000,2500,3000]] for b,k in conditions if k>1])
p('追加条件の平均実発火数の時間窓比較（3 seed×各500区間）：')
table(['b','k','区間1〜500','区間501〜1000','区間2501〜3000'],[[b,k]+[f"{st.mean(int(x['fires']) for s in [0,1,2] for x in byrun[b,k,s][lo:hi]):.4f}" for lo,hi in [(0,500),(500,1000),(2500,3000)]] for b,k in itertools.product([128,256],[16,32,64])])
p('## 7. k=8およびk=32との比較')
table(['b','k','test差 vs k8 (pt) 平均±SD','seed0 / seed1 / seed2 (pt)'],[[b,k,f"{st.mean(ds):+.3f} ± {st.stdev(ds):.3f}",' / '.join(f'{d:+.3f}' for d in ds)] for b,k in itertools.product([128,256],[16,32,64]) for ds in [[float(next(x for x in p8 if int(x['block_size'])==b and int(x['max_fires'])==k and int(x['seed'])==s)['test_difference_vs_k8_pp']) for s in [0,1,2]]]])
table(['b','比較','test対応差 (pt) 平均±SD','seed0 / seed1 / seed2 (pt)'],[[b,'k64−k32',f'{st.mean(ds):+.3f} ± {st.stdev(ds):.3f}',' / '.join(f'{d:+.3f}' for d in ds)] for b in [128,256] for ds in [[100*(float(lookup[b,64,s]['test_accuracy'])-float(lookup[b,32,s]['test_accuracy'])) for s in [0,1,2]]]])
p('## 8. 全54 run記録の個別結果')
p('区間SDは当該runの3,000個の実発火数の標本SD。k1は総数から決まる0/1度数分布に基づき算出する。精度は最終時点、モデル選択はしていない。')
table(['b','k','seed','区分','val精度 %','test精度 %','総発火数','平均発火数/区間','区間SD','最大実発火数'],[[r['block_size'],r['max_fires'],r['seed'],'E8再利用' if r['source']=='reused_E8' else ('第2段階' if int(r['max_fires'])>=16 else '第1段階'),f"{100*float(r['val_accuracy']):.2f}",f"{100*float(r['test_accuracy']):.2f}",r['total_fires'],f"{float(r['mean_fires']):.4f}",f"{float(r['fires_per_interval_sample_sd']):.4f}",r['max_observed_fires']] for r in records])
p('## 9. 観測から分かったことと未検証仮説')
p('9.1 大ブロックの精度低下は発火上限に強く依存する\nb128−b256のtest平均差はk1で7.590pt、k16で0.260pt、k64で0.100ptに縮小した。元E8の大ブロック劣化を、方向情報の質の悪さだけで説明するのは不十分である。多数座標を評価しても1個しか更新できない制約が結果に強く関わっていたと考えられる。ただし実更新数・学習軌跡も変わるため、原因を単独に分離した証明ではない。')
p('9.2 上限に制約されない条件では有効候補座標数が観測できる\nk64の最大実発火数はb128で33、b256で59であり、全区間で64未満だった。この実装では閾値判定と同一座標の競合解消後の全候補座標が更新されている。平均有効候補数は16.331/128≒12.76%、31.976/256≒12.49%。bを2倍にすると有効候補数もほぼ2倍になった。ただし全てが改善行動であるとoracle検証した値ではなく、閾値・K・S適応を固定した今回の観測であり、1/8という一般則を示すものではない。')
p('9.3 更新数の増加と最終精度は比例しない\nk64でb128→256にすると実発火数はほぼ2倍だが、test平均は88.723→88.623%で向上しなかった。またk32→64の追加効果も小さい。一定数を超えた更新の効果が小さくなっていることを示す。限界が候補品質、相互作用、モデル表現、学習長のどれによるかは未分離であり、収束や普遍的な精度上限を確認したわけではない。')
p('9.4 精度と損失は別々に評価する必要がある\nb256でk16/32/64のtest精度は88.380/88.600/88.623%と微増した一方、validation損失は0.546730/0.574536/0.590395と悪化した。test精度とvalidation損失は集合も指標も異なる。確信度の偏りや誤分類の損失増大などは候補となる説明だが、校正や誤分類別分析をしていないため原因は未確定。全指標で改善したとは結論しない。')
p('9.5 大きいkの効果は初期に強く、終盤では差が縮む\nb256の500区間val精度はk16/32/64で73.900/80.067/81.300%、3,000区間では86.800/87.467/87.067%。今回の大きいkは初期の学習進行を速めたが、最終精度は近づいた。初期に大きいk、後半に小さいkへ変えるスケジュールは追試候補であり、今回実施した方法ではない。')
p('9.6 有効候補数は学習中に変化する\nk64の平均発火数は最初500区間→最後500区間で、b128は17.801→15.630、b256は33.640→31.339に減少した。終盤も多数候補が存在するので、候補がゼロになったことだけで精度の頭打ちを説明できない。Sも適応するため、これをそのまま真の改善行動数の減少と同一視しない。')
p('## 10. 解釈の制約とv5.5.1からの更新範囲')
p('・対象はMNIST、浅い2線形層、A32、3,000区間、3 seed。残差A8構造、深いモデル、A4/A3、Transformer、他データへの一般化は未検証。\n・第2段階は第1段階の結果確認後に追加した探索。全体を最初から事前登録された独立確認実験とは呼ばない。最高test平均を用いた今後の推奨は探索の影響を受ける。\n・学習forward予算は同じだが、実更新数は異なる。学習時間・FLOPs・Joule・メモリ帯域の優位性は評価していない。\n・k1対照は歴史的保存結果。ソース版とPyTorch版は一致し、初期validationも一致したが、CPU機種・同時負荷を統一した再測定ではない。\n・複数発火のスコアは証拠の正規化平均であり、真の改善量順ではない。集合更新の損失をoracleで評価しておらず、相互作用比R_int、行動正解率、局所regret、期待降下条件は直接検証していない。\n・大きなkで学習が進むことは、全ての集合更新が損失を下げることや、低実効次元仮説の証明ではない。\n・閾値8、K64、区間末判定・全リセットは維持。初通過理論の実験検証、C8長期積分の十分性、非同期版の陳腐化対策は今回も未検証。\n・v5.5.1のCUDA Graph CPU整理による1.606倍高速化と今回の精度向上は異なる構造・条件・変更。倍率や改善量を掛け合わせない。\n・k>1の試験を追加したことで更新されるのは、E8条件の複数同時発火による学習・精度・発火数の実証範囲である。大域収束や総コスト優位は引き続き未確立。')
p('## 11. 検証・成果物・再現性')
audit=json.loads((R/'audit.json').read_text()); assert audit['passed'] and audit['new_runs']==45
p('実験終了時の保存検証では、全45 runの固定設定、初期validationのE8一致、全135,000区間の発火上限・累積値・forward数、最終集計、保存モデルのINT8三値制約を確認した。区間内の候補損失と発火を再実行して再現する独立監査ではない。test再評価も行っていない。')
p(f'v5.6原稿生成時には成果物マニフェストの{len(manifest)}ファイルのSHA-256を再照合し、全18条件のtest/validation精度、validation損失、発火数、上限到達率の平均と標本SDを全54 seed行から再計算した。135,000区間の連番・発火上限・累積発火総数を照合し、前回27 runの学習成果物が旧ハッシュと一致することを確認した。')
env=json.loads((R/'manifest_k16_64.json').read_text())
p('環境：Python '+env['python'].splitlines()[0]+'\nPyTorch '+env['torch']+'\ntorchvision '+env['torchvision']+'\n各run CPU threads1、最大12 worker。実行環境詳細・データハッシュは各manifest.jsonを参照。')
table(['保存先（リポジトリルート相対）','内容'],[
[str(R.relative_to(ROOT))+'/README.md','全条件の簡潔な比較レポート'],[str(R.relative_to(ROOT))+'/per_seed.csv / aggregate.csv','全54 seed行、18条件の平均・標本SD'],[str(R.relative_to(ROOT))+'/paired_effects.csv / paired_effects_vs_k8.csv','k1・k8に対する対応seed差'],[str(R.relative_to(ROOT))+'/interval_fires.csv','全135,000区間の実発火数'],[str(R.relative_to(ROOT))+'/firing_distribution_per_seed.csv','各seedの0〜k度数分布'],[str(R.relative_to(ROOT))+'/runs/b*-k*-seed*/','区間ログ、設定、最終重み、summary、カウンタ分布'],[str(R.relative_to(ROOT))+'/PROTOCOL.md / PROTOCOL_k16_64.md','第1段階・第2段階の固定条件'],[str(R.relative_to(ROOT))+'/manifest.json / manifest_k16_64.json','環境、実行時ソース・データのハッシュ'],[str(R.relative_to(ROOT))+'/audit.json / artifacts_sha256.json','保存結果の検証と成果物ハッシュ'],[str(R.relative_to(ROOT))+'/before_k16_64_extension/','第2段階追加前のレポート・集計・旧ハッシュ'],['tdt_mnist/results/length-grid-100k-20260905/','元E8対照の保存結果'],['tdt_mnist/run_e8_multifire.py / run_e8_multifire_extension.py / report_e8_multifire.py','実行・集計スクリプト。実行時版はresults/sourcesにも保存']])
p('再実行する場合は成果物を上書きせず、新規の出力先を用意して保存済みcommands/*.jsonの引数とsourcesの学習コードを使う。本版の生成コマンドは python tdt_mnist/paper_v5_6/build_text.py。これは学習やtest評価を実行しない。')
p('## 付録A：原稿生成時の出典ハッシュ')
sourcepaths=[OLD,R/'artifacts_sha256.json',R/'per_seed.csv',R/'aggregate.csv',R/'interval_fires.csv',R/'paired_effects.csv',R/'paired_effects_vs_k8.csv',R/'audit.json',R/'sources/train.py',R/'sources/activation_quantization.py']
table(['ファイル','SHA-256'],[[str(f.relative_to(ROOT)),sha(f)] for f in sourcepaths])
p('## 付録B：v5.5.1全文テキスト（歴史的原記録）')
p('以下はv5.5.1テキストの全内容を変更せず継承する。内部のPDFページ参照はv5.5.1 PDF全194ページへの参照である。旧版の目次・編集注・出典はそのまま保存し、v5.6の追加部とは区別する。\n\n'+'='*72+'\n【v5.5.1全文ここから】\n'+'='*72)
new=''.join(parts);oldtext=OLD.read_text();text=new+oldtext
assert text.endswith(oldtext) and '\x00' not in text and '\ufffd' not in text
OUT.write_text(text,encoding='utf-8')
verification={'passed':True,'version':'5.6','format':'UTF-8 text; no PDF','new_training_performed_for_document':False,'test_reevaluated':False,'records':54,'conditions':18,'new_experimental_runs':45,'historical_baseline_runs':9,'interval_rows':135000,'artifact_hashes_verified':len(manifest),'inherited_v551_sha256':sha(OLD),'output_sha256':sha(OUT),'output_bytes':OUT.stat().st_size,'sources':{str(f.relative_to(ROOT)):sha(f) for f in sourcepaths}}
(Path(__file__).parent/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in verification.items() if k!='sources'},ensure_ascii=False,indent=2))
