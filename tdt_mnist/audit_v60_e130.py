"""Verify retrospective extracts against copied primary summaries and curves."""
import csv,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent/'results/e130-v60-20260924'
def read(p):return json.loads(p.read_text())
def main():
 hashes=read(R/'input_hashes.json')
 for rel,h in hashes.items():assert hashlib.sha256((R/'inputs'/rel).read_bytes()).hexdigest()==h
 runs=read(R/'runs.json');index={r['source']:r for r in runs};curve_count=0
 for r in runs:
  p=R/'inputs'/r['source'];d=read(p);assert d['best_validation']==r['best'];assert d['final_validation']==r['last']
  f=p.parent/'metrics.csv'
  if not f.exists():assert r['max_observed'] is None;continue
  rows=[v for v in csv.DictReader(f.open()) if v.get('accuracy') is not None and v.get('loss') is not None]
  if not rows:continue
  peak=max(rows,key=lambda v:(float(v['accuracy']),-float(v['loss'])));assert float(peak['accuracy'])==r['max_observed']['accuracy'];assert float(peak['loss'])==r['max_observed']['loss']
  assert abs(r['max_minus_cebest_pp']-100*(float(peak['accuracy'])-d['best_validation']['accuracy']))<1e-10;curve_count+=1
 pairs=read(R/'paired_comparisons.json')
 for p in pairs:
  a=index[p['candidate']];b=index[p['control']];assert a['seed']==b['seed'] and a['experiment']==b['experiment']
  for k in ['best','last','max_observed']:
   if p[k] is None:assert a[k] is None or b[k] is None;continue
   assert abs(p[k]['accuracy_pp']-100*(a[k]['accuracy']-b[k]['accuracy']))<1e-10
   assert abs(p[k]['ce_delta']-(a[k]['loss']-b[k]['loss']))<1e-12
 audit=read(R/'INTEGRITY_AUDIT.json');audit.update(independent_extraction_audit=True,summary_runs_verified=len(runs),curves_verified=curve_count,pairs_verified=len(pairs));(R/'INTEGRITY_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
