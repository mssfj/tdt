"""E104 late direct ternary edge scoring versus finite-difference moments."""
import gc,json,time,csv
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import sync
from experiment_v60_e40 import NestedEngine,KS,sha
from forward_coordinate_engine_v2 import VectorEngine
from layer_group_proposals import GROUPS,propose
from moment_vector_engine import MomentVectorEngine
from activation_evaluator import ActivationEvaluator,evaluate_activation
ROOT=HERE/'results/e131-v60-20260924/e104'
@torch.no_grad()
def train(mode,data,seed=0,pair=0):
    activation="relu"
    batch=128;radius=.05
    def evaluate(c,s,data,gain):return evaluate_activation(c,s,data,activation)
    seconds=30;out=ROOT/'screen'/f'{mode}-s{seed}'
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete screen '+str(out))
    setup(seed);start=time.perf_counter();pool=torch.cuda.graph_pool_handle()
    engines=[MomentVectorEngine(l,batch=batch,radius=radius,activation=activation,pool=pool,moment='rms') for l in range(16)]
    select=ActivationEvaluator(7,batch,activation=activation);guard=ActivationEvaluator(2,batch,activation=activation);sync();prep=time.perf_counter()-start
    out.mkdir(parents=True);c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0]
    audit_start=time.perf_counter()
    from audit_v60_e100 import audit
    audit(engines,select,guard,c,s,x,y,batch,'single' if mode=='rms' else mode,out)
    audit_seconds=time.perf_counter()-audit_start
    dr=np.random.default_rng(1315000+pair);vr=np.random.default_rng(1316000+pair)
    cfg=dict(review_experiment='E131',pair=pair,data_seed=1315000+pair,direction_seed=1316000+pair,experiment='E104-initial-joint-layers',group_rule=mode,original_initialization=True,mode=mode,activation=activation,seed=seed,seconds=seconds,radius=radius,batch=batch,test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);best=v['loss'];beststep=0;checkpoint(out/'initial.pt',c,s,cfg,0,validation=v,evidence=[e.state_dict() if hasattr(e,'state_dict') else None for e in engines]);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    groups=[(l,) for l in range(16)] if mode=='rms' else GROUPS
    records=[];step=accepted=work=changes=0;last_eval=0;hist=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)]
    sync();start=time.perf_counter()
    while True:
        step+=1;group=groups[(step-1)%len(groups)];ids=dr.choice(len(x),3*batch,replace=False);pi,si,gi=ids[:batch],ids[batch:2*batch],ids[2*batch:]
        ix,targets=propose(engines,c,s,x[pi],y[pi],vr,group,'pooled' if mode=='rms' else mode);base=c[ix]
        work+=sum(batch*16+2*SHAPES[l][0]*batch*(15-l) for l in group)
        ls=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(ls.argmin());work+=7*batch*16
        local=targets[k];n=int((local!=base).sum());assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and n<=KS[k]
        changed=torch.nonzero(local!=base).flatten();record=dict(step=step,indices=np.asarray(ix)[changed.cpu().numpy()].tolist(),values=local[changed].cpu().tolist(),selection_losses=ls.tolist(),k=KS[k],accepted=False)
        if n:
            gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*batch*16
            record['guard_losses']=gl.tolist()
            if gl[1]<gl[0]:record['accepted']=True;c[ix]=local;accepted+=1;changes+=n
        records.append(record)
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=seconds:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            print('E104',mode,seed,round(elapsed,1),v['accuracy'],flush=True)
        if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state,evidence=[e.state_dict() for e in engines] )
    dump(out/'steps.json',records)
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,audit_seconds=audit_seconds,test_evaluations=0))
    del engines,select,guard;gc.collect();torch.cuda.empty_cache()
