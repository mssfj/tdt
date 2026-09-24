"""Retrospective selection audit; no training or model evaluation."""
import csv,hashlib,json,re,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;B=H.parent;R=H/'results/e130-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):(R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
CONTROLS={39:'baseline',40:'baseline',41:'baseline',42:'baseline',43:'serial16',44:'relu',45:'basis',46:'relu',60:'native',61:'control',62:'control',63:'control',64:'direct',65:'direct',66:'b512_carry',68:'b512_r005',70:'b512_r005',73:'b8192_r001',78:'k32',79:'k32',85:'guarded',86:'relu',87:'cyclic',123:'p1'}
def main():
 R.mkdir(exist_ok=True);hashes={};runs=[];coverage=[];pairings=[]
 def freeze(p):
  rel=p.relative_to(B);h=sha(p);dest=R/'inputs'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);hashes[str(rel)]=h
 roots=sorted([p for p in (H/'results').glob('e*-v60-*') if 31<=int(re.match(r'e(\d+)',p.name)[1])<=129],key=lambda p:(int(re.match(r'e(\d+)',p.name)[1]),p.name))
 for root in roots:
  num=int(re.match(r'e(\d+)',root.name)[1]);before=len(runs);decision={};decision_path=root/'FINAL_DECISION.json'
  if decision_path.exists():decision=read(decision_path)
  for p in root.glob('*.json'):freeze(p)
  for p in root.rglob('summary.json'):
   if any(x in p.relative_to(root).parts for x in ['sources','analysis_sources','inputs']):continue
   if p.parent!=root:freeze(p)
   d=read(p);cfg=d.get('config',{});best=d.get('best_validation');last=d.get('final_validation')
   if not isinstance(best,dict) or not isinstance(last,dict) or 'accuracy' not in best:continue
   runname=p.parent.name;mode=cfg.get('mode',cfg.get('method',cfg.get('condition',runname.split('-s')[0])))
   if num in [44,46]:mode=cfg.get('activation',mode)
   seed=cfg.get('seed',0);metrics=p.parent/'metrics.csv';curve=[]
   if metrics.exists():
    freeze(metrics)
    for row in csv.DictReader(metrics.open()):
     if row.get('accuracy') is not None and row.get('loss') is not None:
      curve.append({k:float(row[k]) for k in ['accuracy','loss','step','seconds'] if row.get(k) not in [None,'']})
   maxrow=max(curve,key=lambda r:(r['accuracy'],-r['loss'])) if curve else None
   run=dict(experiment=root.name,number=num,run=str(p.parent.relative_to(root)),source=str(p.relative_to(B)),mode=mode,seed=seed,statistics=cfg.get('statistics'),parent=cfg.get('parent'),status=d.get('status'),decision_status=decision.get('status'),selected=decision.get('selected'),best=best,last=last,best_step=d.get('best_step'),curve_rows=len(curve),max_observed=maxrow,max_minus_cebest_pp=100*(maxrow['accuracy']-best['accuracy']) if maxrow else None)
   runs.append(run)
  coverage.append(dict(experiment=root.name,number=num,runs=len(runs)-before,decision_status=decision.get('status'),root_summary=(root/'summary.json').exists()))
 for p in sorted((B/'doc').glob('TDT-v6.0_E*.md')):freeze(p)
 for p in sorted(H.glob('E*PROTOCOL.md')):freeze(p)
 for name in ['SEARCH_BUDGET_AMENDMENT.md','ADOPTION_PROTOCOL.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:freeze(H/name)
 for r in runs:
  n=r['number'];control=CONTROLS.get(n,'rms')
  if n==129:
   candidates=[c for c in runs if c['experiment']==r['experiment'] and c['mode']==r['mode'] and c['seed']==r['seed'] and c['statistics']=='reset'] if r['statistics']=='carry' else []
  else:candidates=[c for c in runs if c['experiment']==r['experiment'] and c['mode']==control and c['seed']==r['seed']] if r['mode']!=control else []
  if len(candidates)!=1:continue
  c=candidates[0];d={}
  for key in ['best','last','max_observed']:
   a,b=r.get(key),c.get(key);d[key]=None if not a or not b else {'accuracy_pp':100*(a['accuracy']-b['accuracy']),'ce_delta':a['loss']-b['loss']}
  pairings.append(dict(experiment=r['experiment'],number=n,mode=r['mode'],seed=r['seed'],statistics=r['statistics'],candidate=r['source'],control=c['source'],decision_status=r['decision_status'],**d))
 save('coverage.json',coverage);save('runs.json',runs);save('paired_comparisons.json',pairings);save('input_hashes.json',hashes)
 def flat(r):
  out={k:v for k,v in r.items() if k not in ['best','last','max_observed']}
  for point in ['best','last','max_observed']:
   if r[point]:out.update({point+'_'+k:v for k,v in r[point].items()})
  return out
 rows=[flat(r) for r in pairings];fields=list(dict.fromkeys(k for r in rows for k in r))
 with (R/'paired_comparisons.csv').open('w') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
 for p,h in hashes.items():assert sha(B/p)==h and sha(R/'inputs'/p)==h
 save('INTEGRITY_AUDIT.json',dict(passed=True,input_files=len(hashes),roots=len(coverage),runs=len(runs),pairs=len(pairings),training=0,model_evaluations=0,test_evaluations=0))
 print('coverage',len(coverage),'runs',len(runs),'pairs',len(pairings))
 print('Best accuracy improves but CE does not:')
 for r in pairings:
  d=r['best']
  if d['accuracy_pp']>1e-8 and d['ce_delta']>=0:print(r['experiment'].split('-')[0],r['mode'],r['seed'],d,'last',r['last'])
 print('CE-selected loses at least .04pp against best observed:')
 for r in runs:
  if r['max_minus_cebest_pp'] is not None and r['max_minus_cebest_pp']>=.04-1e-9 and r['number']>=60:print(r['experiment'].split('-')[0],r['run'],round(r['max_minus_cebest_pp'],3),'best',r['best']['accuracy'],'peak',r['max_observed']['accuracy'],'last',r['last']['accuracy'])
if __name__=='__main__':main()
