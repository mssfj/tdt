"""Independent saved-trajectory audit and prespecified reset/carry gate."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import OFF,SHAPES
from forward_coordinate_engine_v2 import KS
H=Path(__file__).resolve().parent;R=H/'results/e129-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(R/n).write_text(json.dumps(x,indent=2)+'\n')
def main():
 parent=read(H/'E126_PARENT.json');assert sha(Path(parent['path']))==parent['sha256'];p=torch.load(parent['path'],map_location='cpu',weights_only=False)
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 records=[]
 for out in sorted((R/'screen').iterdir()):
  s=read(out/'summary.json');cfg=s['config'];assert s['status']=='complete';assert read(out/'audit.json')['passed'];mode=cfg['mode'];carry=cfg['statistics']=='carry'
  if mode!='rms':assert read(out/'exact_audit.json')['passed']
  if carry:assert read(out/'resume_audit.json')['passed']
  ck={k:torch.load(out/f'{k}.pt',map_location='cpu',weights_only=False) for k in ['initial','best','last']+(['step64'] if (out/'step64.pt').exists() else [])}
  assert torch.equal(ck['initial']['codes'],p['codes']);assert cfg['parent_sha256']==parent['sha256']
  for layer,st in enumerate(ck['initial']['evidence']):
   old=p['evidence'][layer];assert st['t']==(old['t'] if carry else 0)
   for name in ['first','second']:assert torch.equal(st[name],old[name] if carry else torch.zeros_like(old[name]))
  metrics=list(csv.DictReader((out/'metrics.csv').open()));best=metrics[0]
  for row in metrics[1:]:
   if float(row['loss'])<float(best['loss'])-1e-7:best=row
  assert int(best['step'])==s['best_step']==ck['best']['step'];assert abs(float(best['loss'])-s['best_validation']['loss'])<1e-12
  assert float(metrics[-1]['seconds'])>=30;assert ck['last']['validation']==s['final_validation']
  codes=p['codes'].numpy().copy();steps=read(out/'steps.json');accepted=changes=work=0
  if s['best_step']==0:assert np.array_equal(codes,ck['best']['codes'].numpy())
  for i,r in enumerate(steps,1):
   l=(i-1)%16;assert r['step']==i and r['layer']==l;assert r['selected_k']==KS[int(np.argmin(r['selection_losses']))]
   ix=np.array(r['change_indices'],dtype=int);v=np.array(r['change_values'],dtype=np.int8);n=len(ix);assert n==r['selected_changes']<=r['selected_k'];assert len(set(ix))==n
   assert np.all((ix>=OFF[l])&(ix<OFF[l+1]));assert np.all(np.abs(v)<=1);assert np.all(np.abs(v.astype(int)-codes[ix])==1)
   take=bool(n and r['guard_losses'][1]<r['guard_losses'][0]);assert take==r['accepted']
   if mode!='rms':
    loss=r['single_losses'];order=sorted([j for j in range(32) if loss[j+1]<loss[0]],key=lambda j:(loss[j+1],j));assert order==r['reranked_order'];assert len(order[:r['selected_k']])==n
    target=codes.copy()
    for j in order[:r['selected_k']]:target[OFF[l]+r['shortlist'][j]]+=r['directions'][j]
    actual=codes.copy();actual[ix]=v;assert np.array_equal(actual,target)
   if take:codes[ix]=v;accepted+=1;changes+=n
   work+=8192*16+2*SHAPES[l][0]*8192*(15-l)+7*8192*16+(2*8192*16 if n else 0)+(33*8192*16 if mode!='rms' else 0)
   for name in ['best','step64']:
    if name in ck and ck[name]['step']==i:assert np.array_equal(codes,ck[name]['codes'].numpy())
  assert np.array_equal(codes,ck['last']['codes'].numpy());assert len(steps)==s['steps'];assert (accepted,changes,work)==(s['accepted'],s['changes'],s['work'])
  for name,cp in ck.items():
   assert torch.equal(cp['scales'],p['scales'])
   if 'evidence' in cp:
    for l,st in enumerate(cp['evidence']):
     expected=cfg['initial_t'][l]+sum((i-1)%16==l for i in range(1,cp['step']+1));assert st['t']==expected
     assert torch.isfinite(st['first']).all() and torch.isfinite(st['second']).all() and (st['second']>=0).all()
  records.append(dict(accepted_first64=sum(bool(t['accepted']) for t in steps[:64]),changes_first64=sum(t['selected_changes'] for t in steps[:64] if t['accepted']),run=out.name,mode=mode,statistics=cfg['statistics'],seed=cfg['seed'],best=s['best_validation'],last=s['final_validation'],step64=ck.get('step64',{}).get('validation'),best_step=s['best_step'],steps=s['steps'],accepted=accepted,changes=changes,seconds=s['loop_seconds'],preparation_seconds=s['preparation_seconds'],audit_seconds=s['audit_seconds']))
 gates={};eligible=[]
 for mode in ['rms','exact_same','exact_independent']:
  a=next(r for r in records if r['mode']==mode and r['statistics']=='reset' and r['seed']==0)['best'];b=next(r for r in records if r['mode']==mode and r['statistics']=='carry' and r['seed']==0)['best']
  tests=dict(higher_accuracy=b['accuracy']>a['accuracy'],lower_ce=b['loss']<a['loss'],parent_gain=b['accuracy']>=parent['validation_accuracy']+.0004-1e-12,parent_ce=b['loss']<parent['validation_loss']);gates[mode]=tests
  if all(tests.values()):eligible.append(mode)
 complete=not eligible or all(any(r['seed']==seed and r['mode']==mode and r['statistics']==st for r in records) for mode in eligible for seed in [1,2] for st in ['reset','carry'])
 save('summary.json',dict(records=records,gates=gates,eligible=eligible,status='complete' if complete else 'confirmation_pending',test_evaluations=0,adopted=False))
 save('INTEGRITY_AUDIT.json',dict(passed=True,runs=len(records),replay_all_modes=True,initial_statistics_exact=True,moment_counts_verified=True,sources_verified=True,ce_checkpoint_selection_verified=True))
 print(json.dumps(read(R/'summary.json'),indent=2))
if __name__=='__main__':main()
