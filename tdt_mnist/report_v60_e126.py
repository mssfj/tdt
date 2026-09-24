"""Audit saved E126 training trajectories and apply fixed screen/confirmation gates."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import OFF,SHAPES
from forward_coordinate_engine_v2 import KS
HERE=Path(__file__).resolve().parent;ROOT=HERE/'results/e126-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,d):(ROOT/name).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')

def main():
    parent=read(HERE/'E126_PARENT.json');assert sha(Path(parent['path']))==parent['sha256'];pck=torch.load(parent['path'],map_location='cpu',weights_only=False)
    for n,h in read(ROOT/'source_hashes.json').items():assert sha(ROOT/'sources'/n)==h
    assert read(ROOT/'cpu_audit.json')['passed']
    records=[]
    def audit(mode,seed):
        out=ROOT/'screen'/f'{mode}-s{seed}';s=read(out/'summary.json');cfg=s['config'];a=read(out/'audit.json')
        assert s['status']=='complete' and s['test_evaluations']==0 and cfg['parent_sha256']==parent['sha256']
        assert a['passed'] and len(a['scalar_finite_difference'])==16
        if mode!='rms':
            a=read(out/'exact_audit.json');assert a['passed'] and len(a['records'])==16
        metrics=list(csv.DictReader((out/'metrics.csv').open()));best=metrics[0]
        for row in metrics[1:]:
            if float(row['loss'])<float(best['loss'])-1e-7:best=row
        assert int(best['step'])==s['best_step'] and float(best['accuracy'])==s['best_validation']['accuracy']
        assert abs(float(best['loss'])-s['best_validation']['loss'])<1e-12
        assert float(metrics[-1]['seconds'])>=30 and int(metrics[-1]['step'])==s['steps']
        checkpoints={n:torch.load(out/f'{n}.pt',map_location='cpu',weights_only=False) for n in ['initial','best','last']}
        for n,ck in checkpoints.items():
            assert ck['codes'].dtype==torch.int8 and bool((ck['codes'].abs()<=1).all()) and torch.equal(ck['scales'],pck['scales'])
        assert torch.equal(checkpoints['initial']['codes'],pck['codes'])
        assert checkpoints['best']['step']==s['best_step'] and checkpoints['best']['validation']==s['best_validation']
        assert checkpoints['last']['step']==s['steps'] and checkpoints['last']['validation']==s['final_validation']
        steps=read(out/'steps.json');assert len(steps)==s['steps'];count=changes=work=0;reconstructed=pck['codes'].numpy().copy()
        if mode!='rms' and s['best_step']==0:assert np.array_equal(checkpoints['best']['codes'].numpy(),reconstructed)
        for i,r in enumerate(steps,1):
            assert r['step']==i and r['layer']==(i-1)%16 and r['mode']==mode
            layer=r['layer'];kindex=int(np.argmin(r['selection_losses']));assert r['selected_k']==KS[kindex]
            n=r['selected_changes'];assert 0<=n<=r['selected_k']
            accepted=n>0 and r['guard_losses'][1]<r['guard_losses'][0] if n else False
            assert r['accepted']==accepted
            count+=accepted;changes+=n*accepted
            work+=8192*16+2*SHAPES[layer][0]*8192*(15-layer)+7*8192*16+(2*8192*16 if n else 0)
            if mode!='rms':
                work+=33*8192*16;ls=r['single_losses'];order=sorted([j for j in range(32) if ls[j+1]<ls[0]],key=lambda j:(ls[j+1],j))
                assert order==r['reranked_order'];assert len(set(r['shortlist']))==32
                selected=order[:r['selected_k']];assert len(selected)==n
                indices=np.array(r['shortlist']);dirs=np.array(r['directions']);base=reconstructed[OFF[layer]:OFF[layer+1]]
                assert np.all(np.abs(base[indices].astype(int)+dirs)<=1) and np.all(np.abs(dirs)==1)
                if accepted:reconstructed[OFF[layer]+indices[selected]]+=dirs[selected].astype(np.int8)
                if i==s['best_step']:assert np.array_equal(reconstructed,checkpoints['best']['codes'].numpy())
        assert count==s['accepted'] and changes==s['changes'] and work==s['work']
        if mode!='rms':assert np.array_equal(reconstructed,checkpoints['last']['codes'].numpy())
        records.append(dict(mode=mode,data_order_seed=seed,**s['best_validation'],steps=s['steps'],accepted=s['accepted'],changes=s['changes'],learning_seconds=s['loop_seconds'],preparation_seconds=s['preparation_seconds'],audit_seconds=s['audit_seconds'],best_step=s['best_step']))
        return s['best_validation']
    def criteria(v,c):return dict(higher_accuracy_than_control=v['accuracy']>c['accuracy'],lower_ce_than_control=v['loss']<c['loss'],parent_gain_at_least_004pp=v['accuracy']>=parent['validation_accuracy']+.0004-1e-12,lower_ce_than_parent=v['loss']<parent['validation_loss'])
    control=audit('rms',0);candidates={m:audit(m,0) for m in ['exact_same','exact_independent']}
    checks={m:criteria(v,control) for m,v in candidates.items()};eligible=[m for m,c in checks.items() if all(c.values())]
    selected=min(eligible,key=lambda m:(candidates[m]['loss'],-candidates[m]['accuracy'],m!='exact_independent')) if eligible else None
    screen=dict(selected=selected,eligible=eligible,criteria=checks)
    if (ROOT/'SCREEN_DECISION.json').exists():assert read(ROOT/'SCREEN_DECISION.json')==screen
    else:save('SCREEN_DECISION.json',screen)
    replications=[];status='failed_short_screen'
    if selected:
        status='confirmation_pending'
        if all((ROOT/'screen'/f'{mode}-s{seed}'/'summary.json').exists() for seed in [1,2] for mode in ['rms',selected]):
            for seed in [1,2]:
                c=audit('rms',seed);v=audit(selected,seed);tests=criteria(v,c);replications.append(dict(data_order_seed=seed,criteria=tests,passed=all(tests.values())))
            status='passed_short_confirmation' if all(r['passed'] for r in replications) else 'failed_short_confirmation'
    save('FINAL_DECISION.json',dict(status=status,selected=selected,screen=screen,replications=replications,records=records,test_evaluations=0,adopted=False,independent_initializations=1))
    save('INTEGRITY_AUDIT.json',dict(passed=True,completed_runs=len(records),parent_and_sources_verified=True,csv_ce_selection_verified=True,step_decisions_and_work_verified=True,exact_trajectories_reconstructed=True,checkpoints_verified=True,report_sha256=sha(Path(__file__))))
    print(json.dumps(read(ROOT/'FINAL_DECISION.json'),indent=2))
if __name__=='__main__':main()
