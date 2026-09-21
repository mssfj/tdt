"""Compare recorded CE-selected validation at shared nominal time budgets."""
from pathlib import Path
import csv,json
H=Path(__file__).resolve().parent
R=H/'results/e122-v60-20260921'
def read(root):
 p=H/'results'/root/'trajectories/s0/metrics.csv'
 rows=list(csv.DictReader(p.open()))
 return [r for r in rows if all(r.get(k) for k in ['seconds','loss','accuracy','step'])]
a=read('e71-v60-20260920');b=read('e122-v60-20260921')
limit=min(float(a[-1]['seconds']),float(b[-1]['seconds']))
comparisons=[]
for budget in [30,60,90,120,150,180,300,600,900,1200,1500,1800,2400,3000,3600,5400,7200]:
 if budget>limit:continue
 pair=[]
 for rows in [a,b]:
  eligible=[r for r in rows if float(r['seconds'])<=budget+1]
  best=float('inf');chosen=None
  for r in eligible:
   if float(r['loss'])<best-1e-7:chosen=r;best=float(r['loss'])
  pair.append(dict(accuracy=float(chosen['accuracy']),loss=best,checkpoint_seconds=float(chosen['seconds']),last_observed_seconds=float(eligible[-1]['seconds']),step=int(chosen['step'])))
 comparisons.append(dict(nominal_budget_seconds=budget,e71=pair[0],e122=pair[1],accuracy_delta=pair[1]['accuracy']-pair[0]['accuracy']))
result=dict(exploratory=True,seed=0,selection='CE minimum with 1e-7 improvement',timing='recorded evaluation timestamps up to budget+1s; no interpolation',learning_clock_excludes_initial_preparation_and_audit=True,comparisons=comparisons)
(R/'common_time_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
