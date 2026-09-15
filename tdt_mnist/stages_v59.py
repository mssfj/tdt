"""Build dependent stages from completed validation-only results."""
import argparse
import json
from experiment_v59 import ROOT,dump
from launch_v59 import launch,bp_config,tdt_config

def build():
    records=[json.loads(p.read_text()) for p in ROOT.glob('runs/E23-*/summary.json')]
    assert len(records)==12,len(records)
    winner=min(records,key=lambda s:s['best_validation']['loss']);gain=winner['config']['gain']
    dump(ROOT/'architecture_selection.json',dict(rule='minimum validation loss among E23; no test',winner=winner['config']['id'],gain=gain,num_weights=99954,linear_layers=16))
    bp=[]
    for mode in ['fixed','dynamic']:
        best=min([s for s in records if s['config']['gain']==gain and s['config']['scale_mode']==mode],key=lambda s:s['best_validation']['loss'])
        for seed in range(3):bp.append(bp_config(f'E24-{mode}-s{seed}',seed,gain,best['config']['lr'],mode,100))
    tdt=[]
    def add(exp,tag,**kw):tdt.append(tdt_config(f'{exp}-{tag}-s0',gain=gain,**kw))
    for k in [1,8,16,32]:add('E25',f'K64-b128-k{k}-t8',k=k)
    for k,threshold in [(16,8),(32,8),(32,12),(32,14),(32,16)]:add('E25',f'K128-b128-k{k}-t{threshold}',K=128,k=k,threshold=threshold)
    add('E25','K256-b128-k16-t16',K=256,threshold=16)
    add('E25','K64-b32-k8-t8',b=32,k=8)
    add('E25','K64-b256-k32-t8',b=256,k=32)
    add('E25','B512',batch=512)
    add('E25','retain',retain=True)
    add('E26','float',method='float')
    add('E26','ridge-b32',method='ridge',b=32,k=8)
    add('E26','ridge-b128',method='ridge',K=128)
    add('E26','c8-guard',guard=True)
    add('E26','float-guard',method='float',guard=True)
    add('E26','layerwise',layerwise=True)
    add('E26','retain-full',retain=True,keep_fired=True)
    for k in [1,8,16]:add('E27',f'direct-k{k}',method='direct',b=64,k=k,guard=True)
    add('E27','direct-B512',method='direct',b=64,k=8,batch=512,guard=True)
    add('E27','direct-layerwise',method='direct',b=64,k=8,guard=True,layerwise=True)
    add('E27','direct-no-guard',method='direct',b=64,k=8)
    dump(ROOT/'E24-manifest.json',bp);dump(ROOT/'E25-E27-manifest.json',tdt)
    return bp,tdt

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['build','bp','tdt']);a=ap.parse_args()
    bp,tdt=build()
    if a.stage=='bp':launch(bp)
    if a.stage=='tdt':launch(tdt)
