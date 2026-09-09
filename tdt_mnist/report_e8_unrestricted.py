"""Audit the unrestricted experiment; append to the immutable prior report snapshot."""
from pathlib import Path
import csv, json, statistics as st, math, hashlib, collections, shutil
from report_e8_multifire import ROOT, R, read, write, sha

def main():
 import torch
 torch.set_num_threads(1)
 archive=R/'before_unrestricted'
 old_hashes=json.loads((archive/'artifacts_sha256.json').read_text())
 # All previously trained artifacts must remain byte-identical.
 for name,digest in old_hashes.items():
  if name.startswith(('runs/','commands/')) or name in ['sources/train.py','sources/activation_quantization.py']:
   assert sha(R/name)==digest, name
 manifest=json.loads((R/'manifest_unrestricted.json').read_text())
 for name,digest in manifest['data_sha256'].items():assert sha(ROOT/name)==digest,name
 for name in ['train.py','activation_quantization.py']:
  assert sha(R/'sources'/name)==manifest['sources'][name],name
 assert sha(R/'PROTOCOL_unrestricted.md')==manifest['protocol_sha256']
 assert json.loads((R/'training_complete_unrestricted.json').read_text())['runs']==3
 baseline=read(R/'baseline_e8_per_seed.csv')
 base={int(r['seed']):r for r in baseline if int(r['block_size'])==128}
 records=[];intervals=[];histograms=[];audits=[];validation=[]
 for s in [0,1,2]:
  run=R/'runs'/f'b100000-k100000-seed{s}'
  config=json.loads((run/'config.json').read_text())
  reference=json.loads((R/'runs'/f'b128-k64-seed{s}'/'config.json').read_text())
  reference.update(block_size=100000,max_fires=100000,output_dir=str(run))
  assert config==reference,(run,'config',[(k,v,reference.get(k)) for k,v in config.items() if v!=reference.get(k)])
  summary=json.loads((run/'summary.json').read_text());rows=read(run/'metrics.csv')
  assert 0<=summary['test']['accuracy']<=1 and math.isfinite(summary['test']['loss'])
  assert len(rows)==3001 and int(rows[0]['step'])==0
  for key,old in [('accuracy','initial_val_accuracy'),('loss','initial_val_loss')]:
   assert summary['initial_validation'][key]==float(base[s][old])
  total=0;counts=collections.Counter();fires=[]
  for step,row in enumerate(rows[1:],1):
   assert int(row['step'])==step
   n=int(row['fires']);assert 0<=n<=100000
   counts[n]+=1;fires.append(n);total+=n
   assert int(row['total_fires'])==total
   assert int(row['train_forward_calls'])==128*step
   assert int(row['train_forward_examples'])==16384*step
   for key,value in row.items():
    if value:assert math.isfinite(float(value)),(run,step,key)
   intervals.append(dict(block_size=100000,max_fires=100000,seed=s,step=step,fires=n,total_fires=total))
  assert total==summary['total_fires']==sum(summary['layer_update_counts'])
  assert summary['train_forward_calls']==384000 and summary['train_forward_examples']==49152000
  assert summary['fire_epochs']==3000-counts[0]
  assert abs(summary['fire_epoch_fraction']-(3000-counts[0])/3000)<1e-12
  valrows=[r for r in rows if r['val_accuracy']]
  assert [int(r['step']) for r in valrows]==[0,500,1000,1500,2000,2500,3000]
  for row in valrows:
   validation.append(dict(seed=s,step=int(row['step']),val_accuracy=float(row['val_accuracy']),val_loss=float(row['val_loss'])))
  for key in ['accuracy','loss']:assert float(rows[-1]['val_'+key])==summary['final_validation'][key]
  model=torch.load(run/'model.pt',map_location='cpu',weights_only=False)
  weights=model['weights'];assert weights.dtype==torch.int8 and weights.numel()==100000 and set(weights.unique().tolist())<={-1,0,1}
  assert json.loads(json.dumps(model['config']))==config
  records.append(dict(block_size=100000,max_fires=100000,seed=s,source='new_run',val_accuracy=summary['final_validation']['accuracy'],val_loss=summary['final_validation']['loss'],test_accuracy=summary['test']['accuracy'],total_fires=total,mean_fires=total/3000,fires_per_interval_sample_sd=st.stdev(fires),max_observed_fires=max(fires),fire_epoch_fraction=summary['fire_epoch_fraction'],full_k_fraction=counts[100000]/3000,train_forward_calls=summary['train_forward_calls'],elapsed_seconds=summary['elapsed_seconds'],interval_series_available=True))
  # Sparse histogram: omitted firing counts have zero intervals.
  for n,count in sorted(counts.items()):
   histograms.append(dict(block_size=100000,max_fires=100000,seed=s,fires=n,interval_count=count,fraction=count/3000,source='measured_interval_log'))
  audits.append(dict(run=run.name,intervals=3000,total_fires=total,passed=True))
 aggregate=dict(block_size=100000,max_fires=100000,n_seeds=3)
 for metric in ['val_accuracy','val_loss','test_accuracy','total_fires','mean_fires','fire_epoch_fraction','full_k_fraction']:
  values=[r[metric] for r in records]
  aggregate[metric+'_mean']=st.mean(values);aggregate[metric+'_sample_sd']=st.stdev(values)
 for key in ['test_difference_pp_mean','test_difference_pp_sample_sd','all_seeds_improved_vs_k1']:aggregate[key]=''
 write(R/'unrestricted_per_seed.csv',records)
 write(R/'unrestricted_aggregate.csv',[aggregate])
 write(R/'unrestricted_interval_fires.csv',intervals)
 write(R/'unrestricted_validation.csv',validation)
 write(R/'per_seed.csv',read(archive/'per_seed.csv')+records)
 write(R/'aggregate.csv',read(archive/'aggregate.csv')+[aggregate])
 write(R/'interval_fires.csv',read(archive/'interval_fires.csv')+intervals)
 write(R/'firing_distribution_per_seed.csv',read(archive/'firing_distribution_per_seed.csv')+histograms)
 for name in ['paired_effects.csv','paired_effects_vs_k8.csv']:
  assert sha(R/name)==sha(archive/name)
 md=['## 全重み・有効候補の採用上限なし（追加実験）','',
 '学習長3,000、seed 0/1/2。毎区間、全100,000重みを候補摂動対象とし、閾値 support ≥ 8 を満たす候補をすべて採用した。実装は b=100000、k=100000。同じ座標の競合辺は従来どおり正規化スコアの高い1辺に絞るため、kによる切り捨ては発生しない。全重みを毎区間変更する意味ではない。', '',
 'E8保存時の学習ソースは無変更。測定64組、batch128、学習forward384,000回/run、閾値8、全リセット、S適応、初期化、データ分割、評価頻度は従来と同じ。testは各seedの最終状態を1回だけ評価。候補の範囲と発火上限を同時に変更しており、同じbのk=1対照はない。摂動距離と候補処理量も増えるため、同じ実時間・総FLOPsでの比較ではない。','',
 '| seed | test精度 % | validation精度 % | validation loss | 総発火数 | 平均発火数/区間 | 最大発火数/区間 |','|---:|---:|---:|---:|---:|---:|---:|']
 for r in records:
  md.append(f"| {r['seed']} | {100*r['test_accuracy']:.3f} | {100*r['val_accuracy']:.3f} | {r['val_loss']:.6f} | {r['total_fires']:,} | {r['mean_fires']:.3f} | {r['max_observed_fires']:,} |")
 md+=['',f"test精度は3 seed平均 **{100*aggregate['test_accuracy_mean']:.3f} ± {100*aggregate['test_accuracy_sample_sd']:.3f}%**、平均発火数/区間は **{aggregate['mean_fires_mean']:,.3f} ± {aggregate['mean_fires_sample_sd']:,.3f}**（いずれもseed間の標本標準偏差）。",'',
 '### 従来条件との記述的比較','',
 '| b | k | test精度 %（平均±標本SD） | 平均発火数/区間 |','|---:|---:|---:|---:|']
 for r in read(archive/'aggregate.csv')+[aggregate]:
  if (int(r['block_size']),int(r['max_fires'])) not in [(64,8),(128,32),(256,64),(100000,100000)]:continue
  md.append(f"| {r['block_size']} | {r['max_fires']} | {100*float(r['test_accuracy_mean']):.3f} ± {100*float(r['test_accuracy_sample_sd']):.3f} | {float(r['mean_fires_mean']):,.3f} |")
 reference=next(r for r in read(archive/'aggregate.csv') if int(r['block_size'])==256 and int(r['max_fires'])==64)
 delta=100*(aggregate['test_accuracy_mean']-float(reference['test_accuracy_mean']))
 md+=['',f"b=256・k=64に対する平均test精度差は {delta:+.3f} ポイント。今回の平均発火数は全重みの {100*aggregate['mean_fires_mean']/100000:.3f}%/区間に相当する。"]
 if delta<0:
  md+=['発火数を大幅に増やしても、今回の全候補・上限なし条件では従来条件より精度が低下した。少数から複数への発火数増加で得た改善を、そのまま無制限まで外挿することはできない。']
 md+=['','同時発火数だけの効果を分離した比較ではない。全重みへの摂動と大規模な一括更新の影響を切り分けるには、全重み候補のままkを制限するなどの追加対照が必要。3 seed・MNIST・今回の学習長に限定した探索結果として扱う。','',
 '### validationの推移','', '| 区間 | seed 0 % | seed 1 % | seed 2 % | 平均 % |','|---:|---:|---:|---:|---:|']
 for step in [0,500,1000,1500,2000,2500,3000]:
  values=[v['val_accuracy']*100 for v in validation if v['step']==step]
  md.append(f"| {step} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {st.mean(values):.3f} |")
 md+=['','### 追加データと検証','',
 '- `unrestricted_per_seed.csv` / `unrestricted_aggregate.csv`：今回3 runの精度・発火数。',
 '- `unrestricted_interval_fires.csv`：今回の9,000区間の発火時系列。`unrestricted_validation.csv`：検証精度と損失の推移。',
 '- 統合版 `per_seed.csv` は57行・19条件（既存E8 9 run＋新規48 run）、`interval_fires.csv` は144,000行。上の旧報告の件数は追加前の記録を指す。',
 '- `aggregate.csv` の今回条件のk=1対応差欄は、同じbの対照がないため空欄。既存の対応差CSVは変更していない。',
 '- `firing_distribution_per_seed.csv` の今回条件は観測された発火数のみを記録する疎な分布。省略された発火数の件数は0。既存条件の分布表現は従来どおり。',
 '- `PROTOCOL_unrestricted.md` / `manifest_unrestricted.json` / `audit_unrestricted.json`：実験条件、実行環境、監査。追加前のレポート・集計は `before_unrestricted/` に保存。',
 '- 全3 runの設定、初期validationのE8一致、9,000区間の発火数・累積値・forward数、最終集計、保存重みのINT8三値制約、既存学習成果物とソース・データのハッシュを検証。監査のための再学習・test再評価は行っていない。',
 '- 最新の統合集計は `python tdt_mnist/report_e8_unrestricted.py` で再生成する。旧集計スクリプト単独では今回条件が含まれない。','']
 (R/'README.md').write_text((archive/'README.md').read_text().rstrip()+'\n\n'+'\n'.join(md))
 audit=dict(passed=True,new_runs=3,interval_rows=9000,train_forward_calls_new_total=1152000,checks=audits,prior_training_artifacts_unchanged=True)
 (R/'audit_unrestricted.json').write_text(json.dumps(audit,indent=2)+'\n')
 oldaudit=json.loads((archive/'audit.json').read_text())
 oldaudit.update(new_runs=48,unrestricted_runs=3,interval_rows=144000,train_forward_calls_new_total=18432000,checks=oldaudit['checks']+audits)
 (R/'audit.json').write_text(json.dumps(oldaudit,indent=2)+'\n')
 shutil.copy2(Path(__file__),R/'sources'/Path(__file__).name)
 hashes={str(p.relative_to(R)):sha(p) for p in R.rglob('*') if p.is_file() and p.name!='artifacts_sha256.json'}
 (R/'artifacts_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
 print('\n'.join(md[:16]))

if __name__=='__main__':main()
