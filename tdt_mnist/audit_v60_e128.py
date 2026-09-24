"""Independent checks against frozen arrays, without importing analysis code."""
import hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent/'results/e128-v60-20260924'; I=R/'inputs'
def read(p): return json.loads(p.read_text())
def main():
 for rel,h in read(R/'input_hashes.json').items(): assert hashlib.sha256((I/rel).read_bytes()).hexdigest()==h
 ends={e['model']:e for e in read(I/'endpoints.json')}; old={(r['mode'],r['step']):r for r in read(I/'guard_decisions.json')}; labels=np.load(I/'train_labels.npy'); checked=0
 endpoints=read(R/'endpoint_decomposition.json'); candidates=read(R/'candidate_decomposition.json')
 for r in endpoints+candidates:
  is_candidate='mode' in r; train=is_candidate or r['split']=='train'
  ak=r['before_key'] if is_candidate else ends[r['before']]['state_key'] if train else r['before']+'_validation'
  bk=r['candidate_key'] if is_candidate else ends[r['after']]['state_key'] if train else r['after']+'_validation'
  with np.load(I/'evaluations'/f'{ak}.npz') as a,np.load(I/'evaluations'/f'{bk}.npz') as b:
   y=labels if train else a['labels']
   for shape,prefix in [('canonical',''),('alternate','alternate_')]:
    if shape not in r: continue
    out=r[shape]; x=a[prefix+'losses'].astype(float); z=b[prefix+'losses'].astype(float); p=a[prefix+'predictions']; q=b[prefix+'predictions']; d=z-x
    groups=np.where(p==y,np.where(q==y,'CC','CW'),np.where(q==y,'WC','WW'))
    assert abs(out['ce_delta']-(z.mean()-x.mean()))<1e-12
    assert out['error_delta']==int((q!=y).sum()-(p!=y).sum())
    for k,g in out['groups'].items():
     indexes=np.flatnonzero(groups==k); v=d[indexes]; assert len(indexes)==g['n']; assert abs(v.sum()/len(y)-g['contribution'])<1e-12
     assert g['ce_decreased']==int(np.count_nonzero(v<0)); assert g['ce_increased']==int(np.count_nonzero(v>0)); assert g['ce_equal']==int(np.count_nonzero(v==0))
     assert g['prediction_changed']==int(np.count_nonzero(p[indexes]!=q[indexes]))
     assert abs(g['improvement_mass']+v[v<0].sum()/len(y))<1e-12; assert abs(g['worsening_mass']-v[v>0].sum()/len(y))<1e-12
     assert g['mean_delta'] is None if len(indexes)==0 else abs(g['mean_delta']-v.mean())<1e-12
    assert abs(sum(g['contribution'] for g in out['groups'].values())-out['ce_delta'])<1e-12
    assert out['groups']['CW']['n']-out['groups']['WC']['n']==out['error_delta']; checked+=1
   if is_candidate:
    o=old[(r['mode'],r['step'])]; assert abs(r['canonical']['ce_delta']-o['train_delta'])<1e-12
    assert r['canonical']['groups']['WC']['n']==o['corrected']; assert r['canonical']['groups']['CW']['n']==o['broken']
   else:
    key='train' if train else 'validation'; assert abs(r['canonical']['ce_delta']-(ends[r['after']][key]['loss']-ends[r['before']][key]['loss']))<1e-12
 telescopes=[]
 for mode in ['exact_same','exact_independent']:
  seq=sorted([r for r in candidates if r['mode']==mode and r['accepted']],key=lambda r:r['step'])
  assert seq[0]['before_key']==ends['e71_best']['state_key']; assert seq[-1]['candidate_key']==ends[f'e126_{mode}_last']['state_key']
  for a,b in zip(seq,seq[1:]): assert a['candidate_key']==b['before_key']
  end=next(r for r in endpoints if r['after']==f'e126_{mode}_last' and r['split']=='train')
  for shape in ['canonical','alternate']:
   ce=sum(r[shape]['ce_delta'] for r in seq); err=sum(r[shape]['error_delta'] for r in seq)
   assert abs(ce-end[shape]['ce_delta'])<1e-12; assert err==end[shape]['error_delta']
   telescopes.append({'mode':mode,'shape':shape,'ce_delta':ce,'error_delta':err})
 audit={'passed':True,'pair_shapes_checked':checked,'input_files_verified':len(read(R/'input_hashes.json')),'telescopes':telescopes}
 (R/'INTEGRITY_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n'); print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
