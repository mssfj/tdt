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
from suffix_direct_engine import DirectEngine
ROOT=HERE/'results/e45b-v60-20260920'
@torch.no_grad()
def train(mode,data,seed):
    activation="silu"
    def evaluate(c,s,data,gain):return evaluate_activation(c,s,data,activation)
    seconds=30;out=ROOT/'screen'/f'{mode}-s{seed}'
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete screen '+str(out))
    setup();start=time.perf_counter()
    engines=[VectorEngine(l,mode='basis',activation=activation) if mode=='basis' else DirectEngine(l,count=int(mode[6:]),activation=activation) for l in range(16)]
    select=ActivationEvaluator(7,128,activation=activation);guard=ActivationEvaluator(2,128,activation=activation);sync();prep=time.perf_counter()-start
    out.mkdir(parents=True);c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0]
    dr=np.random.default_rng(745000+seed);vr=np.random.default_rng(746000+seed)
    cfg=dict(experiment='E45B-screen',mode=mode,activation=activation,seed=seed,seconds=seconds,radius=.05,batch=128,test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);best=v['loss'];beststep=0;checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    step=accepted=work=changes=0;last_eval=0;hist=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)]
    sync();start=time.perf_counter()
    while True:
        step+=1;l=(step-1)%16;ids=dr.choice(len(x),384,replace=False);pi,si,gi=ids[:128],ids[128:256],ids[256:]
        targets=engines[l].propose(c,s,x[pi],y[pi],vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
        population=2*SHAPES[l][0] if mode=='basis' else 2*int(mode[6:])+1;work+=128*16+population*128*(15-l)
        ls=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(ls.argmin());work+=7*128*16
        local=targets[k];n=int((local!=base).sum());assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and n<=KS[k]
        if n:
            gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=256*16
            if gl[1]<gl[0]:c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=seconds:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            print('E45',mode,round(elapsed,1),v['accuracy'],flush=True)
        if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,test_evaluations=0))
    del engines,select,guard;gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def main():
    assert json.loads((HERE/'results/e45-v60-20260920/preflight.json').read_text())['passed']
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'sources').mkdir(exist_ok=True)
    plan=HERE/'E45B_PLAN.json';assert plan.exists()
    for p in [Path(__file__),plan,HERE/'SEARCH_BUDGET_AMENDMENT.md',HERE/'activation_evaluator.py',HERE/'forward_coordinate_engine_v2.py',HERE/'suffix_direct_engine.py']:
        q=ROOT/'sources'/p.name
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();data=datasets()
    for seed in [1,2]:
        for mode in ['basis','direct64']:train(mode,data,seed)
    dump(ROOT/'SCREEN_FINISHED.json',dict(status='complete',runs=4,seconds_per_run=30,test_evaluations=0))
if __name__=='__main__':main()
