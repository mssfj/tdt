"""E108 temporal averaging of forward sensitivities."""
import gc,json,time,csv
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import sync
from experiment_v60_e40 import NestedEngine,KS,sha
from forward_coordinate_engine_v2 import VectorEngine
from suffix_direct_engine_v4 import DirectEngine
from moment_vector_engine import MomentVectorEngine
from consensus_selection import select_consensus
from activation_evaluator import ActivationEvaluator,evaluate_activation
ROOT=HERE/'results/e108-v60-20260921'
@torch.no_grad()
def train(mode,data,seed=0):
    activation="relu"
    def evaluate(c,s,data,gain):return evaluate_activation(c,s,data,activation)
    seconds=30;out=ROOT/'screen'/f'{mode}-s{seed}'
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete screen '+str(out))
    setup(seed);start=time.perf_counter();pool=torch.cuda.graph_pool_handle()
    engines=[MomentVectorEngine(l,activation=activation,pool=pool,moment='rms') for l in range(16)]
    select=ActivationEvaluator(7,128,activation=activation);guard=ActivationEvaluator(2 if mode=='rms' else 7,128,activation=activation);sync();prep=time.perf_counter()-start
    out.mkdir(parents=True);c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0]
    audit_start=time.perf_counter()
    from audit_v60_e108 import audit
    audit(engines,select,guard,c,s,x,y,128,False,out)
    audit_seconds=time.perf_counter()-audit_start
    dr=np.random.default_rng(1085000+seed);vr=np.random.default_rng(1086000+seed)
    cfg=dict(experiment='E108-consensus-selection',second_batch_candidates=guard.p,mode=mode,activation=activation,seed=seed,seconds=seconds,radius=.05,batch=128,test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);best=v['loss'];beststep=0;checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    rescued=0
    step=accepted=work=changes=0;last_eval=0;hist=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)]
    sync();start=time.perf_counter()
    while True:
        step+=1;l=(step-1)%16;ids=dr.choice(len(x),384,replace=False);pi,si,gi=ids[:128],ids[128:256],ids[256:]
        targets=engines[l].propose(c,s,x[pi],y[pi],vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
        work+=128*16+2*SHAPES[l][0]*128*(15-l)
        ls=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));first_k=int(ls.argmin());work+=7*128*16
        if mode=='rms':
            k=first_k;local=targets[k];n=int((local!=base).sum());ok=False
            if n:
                gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=256*16;ok=bool(gl[1]<gl[0])
        else:
            gl=guard.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(gi,(7,1)));work+=7*128*16
            k=select_consensus(ls,gl,mode);local=targets[k];n=int((local!=base).sum());ok=k!=0
            if ok and n:rescued+=int(gl[first_k]>=gl[0])
        assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and n<=KS[k]
        if ok and n:c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=seconds:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            print('E108',mode,seed,round(elapsed,1),v['accuracy'],flush=True)
        if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state,evidence=[e.state_dict() for e in engines] )
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
    dump(out/'summary.json',dict(status='complete',config=cfg,rescued_updates=rescued,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,audit_seconds=audit_seconds,test_evaluations=0))
    del engines,select,guard;gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def main():
    import argparse,ast,hashlib
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=0);parser.add_argument('--modes',nargs='+',default=['rms','mean','worst']);args=parser.parse_args()
    assert json.loads((HERE/'results/e107-v60-20260921/FINAL_DECISION.json').read_text())['status']=='failed_short_screen'
    assert json.loads((HERE/'consensus_selection_cpu_audit.json').read_text())['passed']
    src=ROOT/'sources';src.mkdir(parents=True,exist_ok=True)
    todo=[Path(__file__).stem,'audit_v60_e61'];seen=set()
    while todo:
        name=todo.pop()
        if name in seen:continue
        seen.add(name);p=HERE/(name+'.py');text=p.read_text();q=src/p.name
        if q.exists():assert q.read_text()==text
        else:q.write_text(text)
        for node in ast.walk(ast.parse(text)):
            names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
            for n in names:
                if n and (HERE/(n.split('.')[0]+'.py')).exists():todo.append(n.split('.')[0])
    for name in ['E108_CONSENSUS_SELECTION_PROTOCOL.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:
        q=src/name
        if q.exists():assert q.read_bytes()==(HERE/name).read_bytes()
        else:q.write_bytes((HERE/name).read_bytes())
    setup(args.seed);started=time.perf_counter();data=datasets();sync();dump(ROOT/f'data-s{args.seed}.json',dict(seconds=time.perf_counter()-started))
    for mode in args.modes:train(mode,data,args.seed)
    dump(ROOT/f'FINISHED-s{args.seed}.json',dict(status='complete',modes=args.modes,seconds_per_run=30,test_evaluations=0))
if __name__=='__main__':main()
