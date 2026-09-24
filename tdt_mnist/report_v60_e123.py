"""Independently verify E123 artifacts and apply the preregistered decision."""
import csv, hashlib, json
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e123-v60-20260924'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,d): (ROOT/name).write_text(json.dumps(d,indent=2)+'\n')
parent=read(HERE/'E123_PARENT.json')
assert sha(Path(parent['path']))==parent['sha256']
pck=torch.load(parent['path'],map_location='cpu',weights_only=False)
for name,digest in read(ROOT/'source_hashes.json').items():
    assert sha(ROOT/'sources'/name)==digest
    assert sha(HERE/name)==digest
records=[]
def result(mode,seed):
    path=ROOT/'screen'/f'{mode}-s{seed}'
    s=read(path/'summary.json');cfg=s['config']
    assert s['status']=='complete' and s['test_evaluations']==0
    assert cfg['parent_sha256']==parent['sha256'] and cfg['statistics_reset']
    assert cfg['batch']==8192 and cfg['radius']==.01 and cfg['seconds']==30
    audit=read(path/'audit.json');assert audit['passed'] and len(audit['scalar_finite_difference'])==16
    rows=list(csv.DictReader((path/'metrics.csv').open()))
    chosen=rows[0]
    for row in rows[1:]:
        if float(row['loss'])<float(chosen['loss'])-1e-7: chosen=row
    assert int(chosen['step'])==s['best_step']
    for key in ['loss','accuracy']: assert abs(float(chosen[key])-s['best_validation'][key])<1e-12
    assert float(rows[-1]['seconds'])>=30
    for name in ['initial','best','last']:
        ck=torch.load(path/(name+'.pt'),map_location='cpu',weights_only=False)
        assert torch.equal(ck['scales'],pck['scales'])
        assert ck['codes'].dtype==torch.int8 and bool((ck['codes'].abs()<=1).all())
        if name=='initial': assert torch.equal(ck['codes'],pck['codes'])
    records.append(dict(mode=mode,data_order_seed=seed,**s['best_validation'],steps=s['steps'],accepted=s['accepted'],loop_seconds=s['loop_seconds'],preparation_seconds=s['preparation_seconds'],audit_seconds=s['audit_seconds']))
    return s['best_validation']
def passes(v,c):
    return v['accuracy']>c['accuracy'] and v['loss']<c['loss'] and v['accuracy']>=parent['validation_accuracy']+.0004-1e-12 and v['loss']<parent['validation_loss']
control=result('p1',0)
candidates={m:result(m,0) for m in ['p05','rms']}
eligible=[m for m,v in candidates.items() if passes(v,control)]
selected=min(eligible,key=lambda m:(candidates[m]['loss'],-candidates[m]['accuracy'],0 if m=='p05' else 1)) if eligible else None
status='failed_short_screen'
replications=[]
if selected:
    status='pending_replication'
    if all((ROOT/'screen'/f'{m}-s{s}'/'summary.json').exists() for s in [1,2] for m in ['p1',selected]):
        for seed in [1,2]:
            c=result('p1',seed);v=result(selected,seed)
            replications.append(dict(data_order_seed=seed,passed=passes(v,c)))
        status='passed_short_replication' if all(r['passed'] for r in replications) else 'failed_short_replication'
save('FINAL_DECISION.json',dict(status=status,selected=selected,screen_pass={m:passes(v,control) for m,v in candidates.items()},replications=replications,adopted=False,test_evaluations=0,independent_initializations=1))
save('INTEGRITY_AUDIT.json',dict(passed=True,source_hashes_verified=True,parent_verified=True,ce_selection_verified=True,records=records))
save('artifact_hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
print(json.dumps(dict(status=status,selected=selected,records=records),indent=2))
