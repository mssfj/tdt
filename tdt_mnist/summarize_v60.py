"""Summarize saved E31-E33 diagnostics and enforce the E34 advancement gate."""
import csv,json,statistics
from collections import defaultdict
from pathlib import Path
from experiment_v60 import ROOT
from experiment_v59 import dump

def main():
    items=[];groups=defaultdict(list)
    for p in sorted((ROOT/'diagnostics').glob('*.json')):
        s=json.loads(p.read_text())
        for row in s['rows']:
            r={k:s[k] for k in ['seed','stage','layer','repeat']};r.update(row);items.append(r)
            groups[(r['method'],r['seed'],r['stage'])].append(r)
    summary=[]
    for (method,seed,stage),rows in sorted(groups.items()):
        work=sum(r['proposal_layer_examples']+r['guard_extra_layer_examples'] for r in rows)
        seconds=sum(r['proposal_seconds']+r['guard_seconds'] for r in rows)
        gain=-sum(r['guarded_oracle_delta'] for r in rows)
        summary.append(dict(method=method,seed=seed,stage=stage,n=len(rows),raw_delta=statistics.mean(r['oracle_delta'] for r in rows),guarded_delta=-gain/len(rows),acceptance=statistics.mean(r['guard_accepted'] for r in rows),changes=statistics.mean(r['changed'] for r in rows),proposal_layer_examples=statistics.mean(r['proposal_layer_examples'] for r in rows),proposal_seconds=statistics.mean(r['proposal_seconds'] for r in rows),improvement_per_million_layer_examples=gain/work*1e6,improvement_per_second=gain/seconds))
    if summary:
        with (ROOT/'diagnostic_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n');w.writeheader();w.writerows(summary)
    units=len(list((ROOT/'diagnostics').glob('*.json')));complete=units==144
    checks={};methods=sorted(set(r['method'] for r in items));early={}
    for method in methods:
        early[method]={}
        for seed in [0,1,2]:
            rows=[r for r in items if r['method']==method and r['seed']==seed and r['stage'] in ['initial','early']]
            if len(rows)!=24:continue
            gain=-sum(r['guarded_oracle_delta'] for r in rows);work=sum(r['proposal_layer_examples']+r['guard_extra_layer_examples'] for r in rows)
            early[method][str(seed)]=dict(improvement=gain/len(rows),improvement_per_million_layer_examples=gain/work*1e6)
    if complete:
        for method in methods:
            if 'control' in method:continue
            perseed=[]
            for seed in ['0','1','2']:
                value=early[method][seed];references=[early[c][seed]['improvement_per_million_layer_examples'] for c in ['E31-control-c8','E31-control-direct']]
                perseed.append(value['improvement']>0 and value['improvement_per_million_layer_examples']>max(references))
            checks[method]=dict(passed=all(perseed),per_seed_passed=perseed)
    passed=[m for m,c in checks.items() if c['passed']]
    # Rank on development seed0 only; confirmations are pass/fail, not ranking feedback.
    selected=max(passed,key=lambda m:early[m]['0']['improvement_per_million_layer_examples']) if passed else None
    gate=dict(complete=complete,completed_units=units,expected_units=144,criterion='Positive early guarded gain and gain/work above both controls in each of 3 seeds (stricter than pooled confirmation). Rank passing methods using seed0 only.',checks=checks,early=early,selected=selected,test_evaluations=0)
    dump(ROOT/'E34-gate.json',gate)
    text=['# TDT-v6.0 E31–E33 diagnostics',f'Completed units: {units}/144. Official test evaluations: 0.',f'E34 selected: {selected if complete else "pending"}.','', 'Method | seed | stage | guarded independent loss delta | gain / million layer-examples','--- | --- | --- | ---: | ---:']
    for r in summary:text.append(f"{r['method']} | {r['seed']} | {r['stage']} | {r['guarded_delta']:+.7f} | {r['improvement_per_million_layer_examples']:+.5f}")
    text+=['','Negative loss delta is better. Guard uses a separate training batch.','Layer-example work counts traversed linear layers, not FLOPs: local score matrix products, different layer shapes, quantization and host work are not normalized.','Seconds include proposal work and one candidate guard forward; cached baseline guard overhead is omitted equally across methods. Independent diagnosis cost is excluded.','Seed0 was used for development. Diagnostic examples have historical E30 exposure. This is not a new untouched test.']
    (ROOT/'README.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(dict(completed_units=units,complete=complete,selected=selected,passed=passed)),flush=True)
if __name__=='__main__':main()
