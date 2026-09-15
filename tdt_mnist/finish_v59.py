"""E28 plateau search and E29 confirmation, all selection before test.

This driver only uses registered training/validation outputs, never E30 Oracle
or warm-start diagnostic results to select an update policy.
"""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from experiment_v59 import ROOT,HERE,dump
from launch_v59 import launch
from plateau_v59 import summary,lineage,plateau

def wait_manifest(name):
    configs=json.loads((ROOT/name).read_text())
    while not all((ROOT/'runs'/c['id']/'summary.json').exists() for c in configs):time.sleep(10)

def registered(name,cfg):
    path=ROOT/'adaptive_configs'/f'{name}.json'
    if path.exists():assert json.loads(path.read_text())==cfg
    else:dump(path,dict(cfg))
    launch([cfg]);return cfg['id']

def child(parent,name,steps,**changes):
    c=json.loads((ROOT/'runs'/parent/'config.json').read_text())
    c.update(id=name,resume=parent,steps=steps,**changes)
    return registered(name,c)

def current(s):
    c=s['config']
    return c['method']=='c8' and not any(c.get(k) for k in ['guard','tune_scales','retain','layerwise'])

def available():
    return [json.loads(p.read_text()) for p in ROOT.glob('runs/E28-*/summary.json')]

def to_plateau(parent,label):
    records=[]
    while True:
        s=summary(parent);end=s['end_step'];p=plateau(parent)
        records.append(dict(id=parent,**p))
        dump(ROOT/'plateau'/f'E28-{label}-decisions.json',records)
        # At least 24k, double through 96k; then check fixed 12k extensions.
        if end>=24000 and p['passed']:break
        target=24000 if end<24000 else (end*2 if end<96000 else end+12000)
        parent=child(parent,f'E28-final-{label}-{target//1000}k-s0',target-end)
    # A smaller update regime is checked even after ordinary extension stops.
    cfg=summary(parent)['config'];end=summary(parent)['end_step']
    change=dict(k=max(1,cfg['k']//4))
    if cfg['method']=='c8':change['threshold']=cfg['threshold']+8
    if cfg['method']=='direct':change['min_gain']=0.
    intervention=child(parent,f'E28-final-{label}-small-{end+6000}-s0',6000,**change)
    before=summary(parent)['best_validation'];after=summary(intervention)['best_validation']
    progressed=((before['loss']-after['loss'])/before['loss']>=.002 or after['accuracy']-before['accuracy']>=.001)
    dump(ROOT/'plateau'/f'E28-{label}-small-update.json',dict(parent=parent,intervention=intervention,before=before,after=after,progressed=progressed))
    if progressed:
        parent=intervention
        while not plateau(parent)['passed']:
            end=summary(parent)['end_step'];target=end+12000
            parent=child(parent,f'E28-final-{label}-refined-{target}-s0',12000)
    elif after['loss']<before['loss']:
        # If a tiny improvement is selected, it still needs the stopping check.
        parent=intervention
        while not plateau(parent)['passed']:
            end=summary(parent)['end_step']
            parent=child(parent,f'E28-final-{label}-tiny-{end+6000}-s0',6000)
    dump(ROOT/'plateau'/f'E28-{label}-final.json',dict(id=parent,criterion=plateau(parent)))
    return parent

def confirm(parent,label,seed):
    nodes=lineage(parent);prior=None
    for j,node in enumerate(nodes):
        c=json.loads((ROOT/'runs'/node/'config.json').read_text())
        name=f'E29-{label}-p{j:02d}-s{seed}'
        c.update(id=name,seed=seed)
        if prior:c['resume']=prior
        else:c.pop('resume',None)
        registered(name,c);prior=name
    return prior

def run_program(name,*args):
    subprocess.run([sys.executable,'-B',str(HERE/name),*args],check=True)

if __name__=='__main__':
    wait_manifest('E30-warm-manifest.json')
    launch(json.loads((ROOT/'E28-signal-manifest.json').read_text()))
    # Additional noise-floor intervention: same order of example-evaluation
    # budget per interval as K256/B512, but fewer coordinates and larger batch.
    records=available()
    direct=min([s for s in records if s['config']['method']=='direct'],key=lambda s:s['best_validation']['loss'])
    c8=min([s for s in records if current(s)],key=lambda s:s['best_validation']['loss'])
    changes=[('direct-fine',direct['config']['id'],dict(b=16,batch=8192,guard_batch=8192,k=4,guard=True)),
             ('c8-fine',c8['config']['id'],dict(b=32,batch=1024,guard_batch=2048,k=4,threshold=24,guard=True))]
    rescue_file=ROOT/'E28-final-rescue-plan.json'
    if rescue_file.exists():changes=json.loads(rescue_file.read_text())['conditions']
    else:dump(rescue_file,dict(created_utc=datetime.now(timezone.utc).isoformat(),conditions=changes,selection='training/validation only; no Oracle or test'))
    for label,parent,kw in changes:child(parent,f'E28-{label}-rescue-s0',6000,**kw)
    records=available();best=min(records,key=lambda s:s['best_validation']['loss']);base=min([s for s in records if current(s)],key=lambda s:s['best_validation']['loss'])
    guarded=min([s for s in records if s['config']['method']=='c8' and s['config'].get('guard')],key=lambda s:s['best_validation']['loss'])
    selection=dict(current=base['config']['id'],guarded_c8=guarded['config']['id'],improved=best['config']['id'])
    selection_file=ROOT/'E28-extension-selection.json'
    if selection_file.exists():selection=json.loads(selection_file.read_text())
    else:dump(selection_file,selection)
    final={}
    for label,parent in selection.items():final[label]=to_plateau(parent,label)
    candidate_finals=dict(final)
    dump(ROOT/'E28-converged-candidates.json',candidate_finals)
    winner=min(candidate_finals.values(),key=lambda n:summary(n)['best_validation']['loss'])
    final=dict(current=candidate_finals['current'],improved=winner)
    adjacent_parent=final['improved']
    extended=child(adjacent_parent,'E28-fullstate-probe-s0',6000,method='direct',resume_best=True,full_state=True,b=16,batch=8192,k=1,guard=True,guard_batch=8192,min_gain=0.)
    if summary(extended)['best_validation']['loss'] < summary(adjacent_parent)['best_validation']['loss']:
        while not plateau(extended)['passed']:
            end=summary(extended)['end_step']
            extended=child(extended,f'E28-fullstate-{end+12000}-s0',12000)
        final['improved']=extended
    dump(ROOT/'E28-fullstate-selection.json',dict(adjacent_parent=adjacent_parent,fullstate_trial=extended,selected=final['improved']))
    dump(ROOT/'plateau'/'E28-fullstate-final.json',dict(id=final['improved'],criterion=plateau(final['improved'])))
    before_population=final['improved']
    population=child(before_population,'E28-fullbatch-probe-s0',6000,method='direct',resume_best=True,full_state=True,full_batch=True,b=4,batch=50000,k=1,guard=False,tune_scales=False,min_gain=0.)
    if summary(population)['best_validation']['loss'] < summary(before_population)['best_validation']['loss']:
        while not plateau(population)['passed']:
            end=summary(population)['end_step']
            population=child(population,f'E28-fullbatch-{end+12000}-s0',12000)
        final['improved']=population
    dump(ROOT/'E28-fullbatch-selection.json',dict(parent=before_population,trial=population,selected=final['improved']))
    dump(ROOT/'plateau'/'E28-overall-final.json',dict(id=final['improved'],criterion=plateau(final['improved'])))
    # All final selection remains validation-only.
    dump(ROOT/'E29-frozen-protocol.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),parents=final,seed0_reused=True,confirmation_seeds=[1,2],test_evaluations_so_far=0))
    refs={label:[parent] for label,parent in final.items()}
    for label,parent in final.items():
        for seed in [1,2]:refs[label].append(confirm(parent,label,seed))
    if final['improved']!=adjacent_parent:
        prefix_index=len(lineage(adjacent_parent))-1
        refs['adjacent_improved']=[adjacent_parent]+[f'E29-improved-p{prefix_index:02d}-s{s}' for s in [1,2]]
    refs['ste_fixed']=[f'E24-fixed-s{s}' for s in range(3)]
    refs['ste_dynamic']=[f'E24-dynamic-s{s}' for s in range(3)]
    dump(ROOT/'final_selection.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),groups=refs,selection='minimum validation loss; seed0 policy selection, seeds1/2 confirmation; no test selection'))
    ids=list(dict.fromkeys(name for group in refs.values() for name in group))
    untested=[name for name in ids if not (ROOT/'runs'/name/'test.json').exists()]
    if untested:run_program('experiment_v59.py','test','--ids',*untested)
    run_program('audit_v59.py','saved')
    run_program('diagnose_v59.py','--ids',*ids)
    run_program('report_v59.py')
    dump(ROOT/'FINISHED.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),groups=refs))
    print('STUDY FINISHED',flush=True)
