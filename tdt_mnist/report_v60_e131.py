"""Independent full update replay and frozen precision-first paired decision."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import initial,OFF,SHAPES
from layer_group_proposals import GROUPS,KS
H=Path(__file__).resolve().parent;R=H/'results/e131-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):(R/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
 torch.set_num_threads(1)
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 parents=read(R/'parents.json')
 for p in parents.values():assert sha(Path(p['path']))==p['sha256']==sha(Path(p['copy']))
 rows=[]
 for family in [80,62,66,104]:
  for out in sorted((R/f'e{family}/screen').glob('*')):
   if not (out/'summary.json').exists():continue
   s=read(out/'summary.json');cfg=s['config'];seed=cfg['seed'];mode=cfg['mode'];pair=cfg['pair'];assert cfg['seconds']==30 and cfg['data_seed']==1315000+pair
   assert read(out/'audit.json')['passed'];assert s['status']=='complete'
   ck={n:torch.load(out/f'{n}.pt',map_location='cpu',weights_only=False) for n in ['initial','best','last']}
   if family in [62,66]:
    parent=parents[f'e{family}-s{seed}'];assert cfg['parent_sha256']==parent['sha256'];pc=torch.load(parent['copy'],map_location='cpu',weights_only=False);c0,scale=pc['codes'],pc['scales']
   else:c0,scale=initial(seed)
   assert torch.equal(c0,ck['initial']['codes']);assert all(torch.equal(scale,k['scales']) for k in ck.values())
   for l,st in enumerate(ck['initial']['evidence']):
    if family==62:
     if mode=='ema05':assert not st['seen'].any() and np.isinf(st['evidence']).all() and (st['states']==3).all()
    else:
     for key in ['first','second']:
      assert torch.equal(st[key],pc['evidence'][l][key] if family==66 else torch.zeros_like(st[key]))
     assert st['t']==(pc['evidence'][l]['t'] if family==66 else 0)
   if family==66:assert read(out/'resume_audit.json')['passed']
   codes=c0.numpy().copy();steps=read(out/'steps.json');accepted=changes=work=0;visits=[0]*16
   if s['best_step']==0:assert np.array_equal(codes,ck['best']['codes'].numpy())
   for i,r in enumerate(steps,1):
    assert r['step']==i;ix=np.array(r['indices'],dtype=int);v=np.array(r['values'],dtype=np.int8);n=len(ix)
    group=GROUPS[(i-1)%len(GROUPS)] if family==104 and mode=='pooled' else [(i-1)%16]
    allowed=np.concatenate([np.arange(OFF[l],OFF[l+1]) for l in group]);assert np.isin(ix,allowed).all()
    for l in group:visits[l]+=1
    assert len(set(ix))==n and n<=r['k']==KS[int(np.argmin(r['selection_losses']))]
    assert np.all(np.abs(v)<=1) and np.all(np.abs(v.astype(int)-codes[ix])==1)
    take=bool(n and r['guard_losses'][1]<r['guard_losses'][0]);assert take==r['accepted']
    if take:codes[ix]=v;accepted+=1;changes+=n
    if i==s['best_step']:assert np.array_equal(codes,ck['best']['codes'].numpy())
    b=cfg['batch'];work+=sum(b*16+(129*b*(15-l) if family==62 else 2*SHAPES[l][0]*b*(15-l)) for l in group)+7*b*16+(2*b*16 if n else 0)
   assert np.array_equal(codes,ck['last']['codes'].numpy());assert len(steps)==s['steps'];assert (accepted,changes,work)==(s['accepted'],s['changes'],s['work'])
   if family!=62:
    for l,st in enumerate(ck['last']['evidence']):assert st['t']==ck['initial']['evidence'][l]['t']+visits[l]
   metrics=list(csv.DictReader((out/'metrics.csv').open()));best=metrics[0]
   for row in metrics[1:]:
    if float(row['loss'])<float(best['loss'])-1e-7:best=row
   assert int(best['step'])==s['best_step']==ck['best']['step'];assert abs(float(best['loss'])-s['best_validation']['loss'])<1e-6
   assert float(best['accuracy'])==s['best_validation']['accuracy'];last=metrics[-1];assert float(last['seconds'])>=30;assert int(last['step'])==s['steps']
   assert ck['last']['validation']==s['final_validation'];assert float(last['accuracy'])==s['final_validation']['accuracy'];assert abs(float(last['loss'])-s['final_validation']['loss'])<1e-12
   rows.append(dict(family=family,mode=mode,seed=seed,pair=pair,best=s['best_validation'],last=s['final_validation'],steps=s['steps'],accepted=accepted,changes=changes,seconds=s['loop_seconds'],preparation_seconds=s['preparation_seconds'],audit_seconds=s['audit_seconds'],best_step=s['best_step']))
 decisions=[]
 for family,control,candidate in [(80,'rms','innovation'),(62,'control','ema05'),(66,'b512_carry','b2048_carry'),(104,'rms','pooled')]:
  differences=[]
  for pair in range(3):
   a=next((r for r in rows if r['family']==family and r['pair']==pair and r['mode']==control),None);b=next((r for r in rows if r['family']==family and r['pair']==pair and r['mode']==candidate),None)
   if a is None or b is None:continue
   differences.append(dict(pair=pair,seed=a['seed'],**{k:{'accuracy_pp':100*(b[k]['accuracy']-a[k]['accuracy']),'ce_delta':b[k]['loss']-a[k]['loss']} for k in ['best','last']}))
  if len(differences)!=3:decisions.append(dict(family=family,status='pending',differences=differences));continue
  means={k:{field:float(np.mean([d[k][field] for d in differences])) for field in ['accuracy_pp','ce_delta']} for k in ['best','last']};acc=[d['last']['accuracy_pp'] for d in differences];passed=means['last']['accuracy_pp']>=.1-1e-9 and sum(x>1e-9 for x in acc)>=2 and min(acc)>=-.2-1e-9
  status='precision_recheck_passed' if passed else 'ce_only_candidate' if means['last']['ce_delta']<0 and min(acc)>=-1e-9 else 'recheck_not_met'
  decisions.append(dict(family=family,status=status,differences=differences,means=means,terminal_accuracy_sd_pp=float(np.std(acc,ddof=1)),ce_direction='improves' if means['last']['ce_delta']<0 else 'worsens',gate=dict(mean_at_least_01pp=means['last']['accuracy_pp']>=.1-1e-9,positive_at_least_two=sum(x>1e-9 for x in acc)>=2,worst_at_least_minus02pp=min(acc)>=-.2-1e-9)))
 save('summary.json',dict(status='complete' if len(rows)==24 else 'running',runs=rows,decisions=decisions,test_evaluations=0))
 save('INTEGRITY_AUDIT.json',dict(passed=True,completed_runs=len(rows),all_update_replay=True,initial_states_verified=True,statistics_verified=True,ce_selection_and_terminal_verified=True,source_and_parent_hashes_verified=True))
 print(json.dumps(decisions,indent=2))
if __name__=='__main__':main()
