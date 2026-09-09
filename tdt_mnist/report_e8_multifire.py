"""Audit saved E8 follow-up outputs and report paired accuracy and interval fires."""
from pathlib import Path
import csv,json,statistics as st,hashlib,itertools,math
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'tdt_mnist/results/e8-multifire-3000-20260909'
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 import torch
 torch.set_num_threads(1)
 baseline=read(ROOT/'tdt_mnist/results/length-grid-100k-20260905/per_seed.csv')
 baseline=[r for r in baseline if int(r['steps'])==3000]
 assert len(baseline)==9
 write(R/'baseline_e8_per_seed.csv',baseline)
 base={(int(r['block_size']),int(r['seed'])):r for r in baseline}
 records=[];intervals=[];histograms=[];paired=[]
 for r in baseline:
  fires=int(float(r['total_fires'])); records.append(dict(block_size=int(r['block_size']),max_fires=1,seed=int(r['seed']),source='reused_E8',val_accuracy=float(r['val_accuracy']),val_loss=float(r['val_loss']),test_accuracy=float(r['test_accuracy']),total_fires=fires,mean_fires=fires/3000,fires_per_interval_sample_sd=math.sqrt((fires-fires*fires/3000)/2999),max_observed_fires=int(fires>0),fire_epoch_fraction=float(r['fire_epoch_fraction']),full_k_fraction=fires/3000,train_forward_calls=int(r['train_forward_calls']),elapsed_seconds='',interval_series_available=False))
  # For k=1, aggregate totals uniquely determine the count distribution, not time order.
  for n,count in [(0,3000-fires),(1,fires)]:histograms.append(dict(block_size=int(r['block_size']),max_fires=1,seed=int(r['seed']),fires=n,interval_count=count,fraction=count/3000,source='derived_from_E8_totals'))
 audits=[]
 conditions=list(itertools.product([64,128,256],[2,4,8],[0,1,2]))+list(itertools.product([128,256],[16,32,64],[0,1,2]))
 for b,k,s in conditions:
  run=R/'runs'/f'b{b}-k{k}-seed{s}'
  summary=json.loads((run/'summary.json').read_text());config=json.loads((run/'config.json').read_text()); rows=read(run/'metrics.csv')
  expected={'steps':3000,'block_size':b,'max_fires':k,'seed':s,'batch_seed':s+100000,'data_seed':0,'hidden_size':1000,'activation_precision':'a32','threshold':8,'measurements':64,'batch_size':128,'oracle_every':0,'device':'cpu','threads':1,'counter_bits':8,'leak':1.,'scale':.02,'scale_ema':.1,'min_scale':1e-5,'zero_rate':1/3,'gain':1.,'train_size':10000,'val_size':1000,'test_size':10000,'eval_every':500,'pool_shape':[9,10],'num_params':100000}
  for key,value in expected.items():assert config[key]==value,(run,key)
  assert len(rows)==3001
  for key,old in [('accuracy','initial_val_accuracy'),('loss','initial_val_loss')]:assert summary['initial_validation'][key]==float(base[b,s][old]),(run,'initial',key)
  updates=rows[1:];total=0;counts={n:0 for n in range(k+1)}
  for step,row in enumerate(updates,1):
   assert int(row['step'])==step
   n=int(row['fires']);assert 0<=n<=k
   total+=n;counts[n]+=1
   assert int(row['total_fires'])==total
   assert int(row['train_forward_calls'])==128*step
   assert int(row['train_forward_examples'])==128*128*step
   for key,value in row.items():
    if value:assert math.isfinite(float(value)),(run,step,key)
   intervals.append(dict(block_size=b,max_fires=k,seed=s,step=step,fires=n,total_fires=total))
  assert total==summary['total_fires']==sum(summary['layer_update_counts'])
  assert summary['train_forward_calls']==384000
  assert summary['train_forward_examples']==49152000
  assert summary['fire_epochs']==3000-counts[0]
  assert abs(summary['fire_epoch_fraction']-(3000-counts[0])/3000)<1e-12
  assert [int(r['step']) for r in rows if r['val_accuracy']]==[0,500,1000,1500,2000,2500,3000]
  assert float(rows[-1]['val_accuracy'])==summary['final_validation']['accuracy']
  model=torch.load(run/'model.pt',map_location='cpu',weights_only=False)
  weights=model['weights'];assert weights.dtype==torch.int8 and weights.numel()==100000 and set(weights.unique().tolist())<={-1,0,1}
  assert json.loads(json.dumps(model['config']))==config
  rec=dict(block_size=b,max_fires=k,seed=s,source='new_run',val_accuracy=summary['final_validation']['accuracy'],val_loss=summary['final_validation']['loss'],test_accuracy=summary['test']['accuracy'],total_fires=total,mean_fires=total/3000,fires_per_interval_sample_sd=st.stdev([int(row['fires']) for row in updates]),max_observed_fires=max(n for n,count in counts.items() if count),fire_epoch_fraction=summary['fire_epoch_fraction'],full_k_fraction=counts[k]/3000,train_forward_calls=summary['train_forward_calls'],elapsed_seconds=summary['elapsed_seconds'],interval_series_available=True)
  records.append(rec)
  paired.append(dict(block_size=b,max_fires=k,seed=s,test_difference_pp=100*(rec['test_accuracy']-float(base[b,s]['test_accuracy'])),val_difference_pp=100*(rec['val_accuracy']-float(base[b,s]['val_accuracy']))))
  for n,count in counts.items():histograms.append(dict(block_size=b,max_fires=k,seed=s,fires=n,interval_count=count,fraction=count/3000,source='measured_interval_log'))
  audits.append({'run':run.name,'intervals':3000,'total_fires':total,'passed':True})
 records.sort(key=lambda r:(r['block_size'],r['max_fires'],r['seed']))
 write(R/'per_seed.csv',records);write(R/'interval_fires.csv',intervals);write(R/'firing_distribution_per_seed.csv',histograms);write(R/'paired_effects.csv',paired)
 aggregates=[]
 for b,k in sorted({(r['block_size'],r['max_fires']) for r in records}):
  rows=[r for r in records if r['block_size']==b and r['max_fires']==k]
  item={'block_size':b,'max_fires':k,'n_seeds':len(rows)}
  for metric in ['val_accuracy','val_loss','test_accuracy','total_fires','mean_fires','fire_epoch_fraction','full_k_fraction']:
   values=[r[metric] for r in rows]; item[metric+'_mean']=st.mean(values);item[metric+'_sample_sd']=st.stdev(values)
  diffs=[r['test_difference_pp'] for r in paired if r['block_size']==b and r['max_fires']==k] if k!=1 else [0,0,0]
  item['test_difference_pp_mean']=st.mean(diffs);item['test_difference_pp_sample_sd']=st.stdev(diffs)
  item['all_seeds_improved_vs_k1']=all(d>0 for d in diffs) if k!=1 else ''
  aggregates.append(item)
 write(R/'aggregate.csv',aggregates)
 md=['# E8追試：3,000区間での複数同時発火','', '前回27 run（b=64/128/256、k=2/4/8）に、追加18 run（b=128/256、k=16/32/64）を追記。各seed0/1/2、計45 runを完了。k=1はE8の保存済み9 runを再利用し、再学習・test再評価していない。', '', 'E8保存時ソースを無変更で使用。90→1000→10、ReLU、三値重み100,000、A32/FP32、閾値8、K64、batch128、全リセット。各新規runの学習forwardは384,000回、前回10,368,000回＋今回6,912,000回＝合計17,280,000回。validationは初期と500区間ごと、testは最終時1回。', '', '値は3 seed平均±標本標準偏差。差は同じb・seedのk=1に対する対応差。kは最大発火数であり、候補不足時には減る。', '', '| b | 最大発火k | test精度 % | k=1との差 pt | 平均発火数/区間 | k個発火した区間 % |','|---:|---:|---:|---:|---:|---:|']
 for r in aggregates:
  md.append(f"| {r['block_size']} | {r['max_fires']} | {100*r['test_accuracy_mean']:.3f} ± {100*r['test_accuracy_sample_sd']:.3f} | {r['test_difference_pp_mean']:+.3f} ± {r['test_difference_pp_sample_sd']:.3f} | {r['mean_fires_mean']:.4f} ± {r['mean_fires_sample_sd']:.4f} | {100*r['full_k_fraction_mean']:.2f} |")

 previous={(r['block_size'],r['seed']):r for r in records if r['max_fires']==8}
 extension_pairs=[]
 for r in records:
  if r['max_fires']>=16:
   old=previous[r['block_size'],r['seed']]
   extension_pairs.append(dict(block_size=r['block_size'],max_fires=r['max_fires'],seed=r['seed'],test_difference_vs_k8_pp=100*(r['test_accuracy']-old['test_accuracy']),val_difference_vs_k8_pp=100*(r['val_accuracy']-old['val_accuracy'])))
 write(R/'paired_effects_vs_k8.csv',extension_pairs)
 md+=['','## 今回の追加条件とk=8との差','','追加18 run。k=8の保存済み結果からの対応差を示す。前回の結果を確認後に追加された探索であり、独立した確認実験とは扱わない。','','| b | k | test精度差 vs k8 (pt) | 全3 seedで改善 |','|---:|---:|---:|:---:|']
 for b,k in itertools.product([128,256],[16,32,64]):
  diffs=[r['test_difference_vs_k8_pp'] for r in extension_pairs if r['block_size']==b and r['max_fires']==k]
  md.append(f"| {b} | {k} | {st.mean(diffs):+.3f} ± {st.stdev(diffs):.3f} | {'はい' if all(d>0 for d in diffs) else 'いいえ'} |")
 md+=['','前回レポートは `before_k16_64_extension/README.md`、追加条件は `PROTOCOL_k16_64.md`、追加実行環境は `manifest_k16_64.json` に保存。']
 md+=['','## 保存データ','','- `interval_fires.csv`：45 run×3,000区間＝135,000行（今回追加54,000行）。b/k/seed/step/fires/total_fires。','- `runs/b*-k*-seed*/metrics.csv`：区間別発火数に加えS、カウンタ、累積forward、validationなど。','- `firing_distribution_per_seed.csv`：0〜k個発火の分布。k=1は既存総発火数から件数だけ復元し、区間順は復元していない。','- `per_seed.csv` / `aggregate.csv` / `paired_effects.csv`：全seed、平均・標本SD、対応差。','- `runs/*/model.pt`：最終三値重み・設定。','- `PROTOCOL.md` / `manifest.json` / `audit.json` / `artifacts_sha256.json`：固定条件・環境・検証・ハッシュ。','','## 検証と解釈','','全45 runの設定、初期validationのE8一致、全135,000区間の発火上限・累積値・forward数、最終集計、保存モデルの三値制約を確認した。これは保存損失から全学習を再実行する独立再現監査ではない。集計・監査のための追加学習・test再評価は実施していない。','','精度差はMNIST・固定予算・3 seedでの記述的結果。同じ候補評価回数でも実遷移数が異なる。複数更新の相互作用の因果分離、統計的有意差、他モデルへの一般化は主張しない。最大12 CPU workerの資源共有があるため、旧E8との速度優位は評価しない。','']
 (R/'README.md').write_text('\n'.join(md))
 (R/'audit.json').write_text(json.dumps({'passed':True,'new_runs':45,'extension_runs':18,'previous_runs':27,'reused_baseline_runs':9,'interval_rows':len(intervals),'train_forward_calls_new_total':sum(r['train_forward_calls'] for r in records if r['source']=='new_run'),'checks':audits},indent=2)+'\n')
 hashes={str(p.relative_to(R)):sha(p) for p in R.rglob('*') if p.is_file() and p.name!='artifacts_sha256.json'}
 (R/'artifacts_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
 print('\n'.join(md[:25]))
if __name__=='__main__':main()
