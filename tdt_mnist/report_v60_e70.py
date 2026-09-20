import json
from pathlib import Path
import torch
from experiment_v59 import HERE,dump
r=HERE/'results/e70-v60-20260920';rows=[];anchor=None
for stream in range(3):
 root=HERE/'results/e68-v60-20260920' if stream==0 else r
 pair=[]
 for mode in ['b512_r005','b8192_r001']:
  d=root/f'screen/{mode}-s{stream}'
  s=json.loads((d/'summary.json').read_text());ck=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
  if anchor is None:anchor=ck
  assert all(torch.equal(anchor[k],ck[k]) for k in ['codes','scales'])
  pair.append(s['best_validation'])
 a,b=pair
 rows.append(dict(stream=stream,model_seed=0,control=a,candidate=b,passed=b['accuracy']>a['accuracy'] and b['loss']<a['loss'] and b['accuracy']>=anchor['validation']['accuracy']))
passed=all(v['passed'] for v in rows[1:])
dump(r/'RESAMPLING_STATUS.json',dict(status='complete',passed=passed,rows=rows,independent_model_seeds=False,adopted=False,test_evaluations=0))
lines=['# E70 後半条件の学習batch再標本化確認','','すべて同一のE67R2 seed0 bestが親。モデル初期化seedの再現試験ではない。各条件30秒、親学習1380.653秒を別途必要とする。主指標は親を含むCE最小checkpoint。','','|batch乱数stream|B512/r0.05|B8192/r0.01|CE差|','|---|---:|---:|---:|']
for v in rows:lines.append(f"|{v['stream']}|{100*v['control']['accuracy']:.2f}%|{100*v['candidate']['accuracy']:.2f}%|{v['candidate']['loss']-v['control']['loss']:+.6f}|")
lines+=['','追加両streamの移行条件：'+('通過' if passed else '未達')+'。独立モデルseedの再現性・STE超えは未確認。test0、採択なし。','全6条件の親codes/scales完全一致を確認。stream0はE68の事前選択に使用した値で、追加確認の独立性を水増ししない。']
(HERE.parent/'doc/TDT-v6.0_E70_再標本化比較.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(passed=passed,rows=rows)))
