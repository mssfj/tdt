"""E43 short proposal-engine learning screen, enabled after numerical preflight."""
import gc,json,time,csv
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import sync
from experiment_v60_e40 import NestedEngine,KS,sha
from forward_coordinate_engine_v2 import VectorEngine
from activation_evaluator import ActivationEvaluator,evaluate_activation
from hierarchical_direct_engine import HierarchicalEngine as DirectEngine
ROOT=HERE/'results/e58-v60-20260920'
@torch.no_grad()
def train(mode,data):
    activation="silu"
    batch=int(mode.split("b")[-1]);full=mode.startswith("full")
    def evaluate(c,s,data,gain):return evaluate_activation(c,s,data,activation)
    seed=0;seconds=30;out=ROOT/'screen'/mode
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete screen '+str(out))
    setup();start=time.perf_counter()
    pool=torch.cuda.graph_pool_handle()
    engines=[DirectEngine(l,batch=batch,count=64,activation=activation,full_state=full,pool=pool) for l in range(16)]
    select=ActivationEvaluator(7,batch,activation=activation);guard=ActivationEvaluator(2,batch,activation=activation);sync();prep=time.perf_counter()-start
    out.mkdir(parents=True);parent=HERE/'results/e46-v60-20260920/screen/silu/last.pt';ck=torch.load(parent,map_location='cpu',weights_only=False);c,s=ck['codes'].cuda(),ck['scales'].cuda();x,y=data[0]
    from audit_v60_e47 import audit
    audit(engines,select,guard,c,s,x,y,batch,full,out)
    for engine in engines:assert len(torch.unique(engine.indices))==64
    dr=np.random.default_rng(745000);vr=np.random.default_rng(746000)
    cfg=dict(experiment='E58-hierarchical',mode=mode,activation=activation,seed=seed,seconds=seconds,batch=batch,full_state=full,parent=str(parent),parent_sha256=sha(parent),inherited_learning_budget_seconds=30,test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);best=v['loss'];beststep=0;checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    step=accepted=work=changes=0;last_eval=0;hist=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)]
    sync();start=time.perf_counter()
    while True:
        step+=1;l=(step-1)%16;ids=dr.choice(len(x),3*batch,replace=False);pi,si,gi=ids[:batch],ids[batch:2*batch],ids[2*batch:]
        targets=engines[l].propose(c,s,x[pi],y[pi],vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
        work+=2*batch*16+(2*SHAPES[l][0]+129)*batch*(15-l)
        ls=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(ls.argmin());work+=7*batch*16
        local=targets[k];n=int((local!=base).sum());assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=(2 if full else 1)).all()) and n<=KS[k]
        if n:
            gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*batch*16
            if gl[1]<gl[0]:c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=seconds:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            print('E58',mode,round(elapsed,1),v['accuracy'],flush=True)
        if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,test_evaluations=0))
    del engines,select,guard;gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'sources').mkdir(exist_ok=True)
    plan=HERE/'E58_HIERARCHICAL_PROTOCOL.md';assert plan.exists()
    for p in [Path(__file__),plan,HERE/'SEARCH_BUDGET_AMENDMENT.md',HERE/'activation_evaluator.py',HERE/'forward_coordinate_engine_v2.py',HERE/'suffix_direct_engine_v4.py',HERE/'hierarchical_direct_engine.py',HERE/'audit_v60_e47.py']:
        q=ROOT/'sources'/p.name
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();data=datasets()
    for mode in ['full-b2048']:train(mode,data)
    dump(ROOT/'SCREEN_FINISHED.json',dict(status='complete',runs=1,seconds_per_run=30,test_evaluations=0))
if __name__=='__main__':main()
