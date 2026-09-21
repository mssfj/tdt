"""E101 late direct ternary edge scoring versus finite-difference moments."""
import gc,json,time,csv
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import sync
from experiment_v60_e40 import NestedEngine,KS,sha
from forward_coordinate_engine_v2 import VectorEngine
from stochastic_guard import accept_guard
from probabilistic_selection import choose_candidate
from moment_vector_engine import MomentVectorEngine
from activation_evaluator import ActivationEvaluator,evaluate_activation
ROOT=HERE/'results/e101-v60-20260921'
@torch.no_grad()
def train(mode,data,seed=0):
    activation="relu"
    batch=8192;radius=.01;carry=False
    def evaluate(c,s,data,gain):return evaluate_activation(c,s,data,activation)
    seconds=30;out=ROOT/'screen'/f'{mode}-s{seed}'
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete screen '+str(out))
    setup(seed);start=time.perf_counter();pool=torch.cuda.graph_pool_handle()
    engines=[MomentVectorEngine(l,batch=batch,radius=radius,activation=activation,pool=pool,moment='rms') for l in range(16)]
    select=ActivationEvaluator(7,batch,activation=activation);guard=ActivationEvaluator(2,batch,activation=activation);sync();prep=time.perf_counter()-start
    out.mkdir(parents=True);parent=HERE/'results/e71-v60-20260920/trajectories/s0/best.pt';ck=torch.load(parent,map_location='cpu',weights_only=False);c,s=ck['codes'].cuda(),ck['scales'].cuda();x,y=data[0]
    audit_start=time.perf_counter()
    from audit_v60_e77 import audit
    audit(engines,select,guard,c,s,x,y,batch,False,out)
    if carry:
        for e,st in zip(engines,ck['evidence']):
            assert st['moment']=='rms'
            e.first.copy_(st['first']);e.second.copy_(st['second']);e.t=st['t']
            assert torch.equal(e.first.cpu(),st['first']) and torch.equal(e.second.cpu(),st['second'])
    audit_seconds=time.perf_counter()-audit_start
    dr=np.random.default_rng(1015000+seed);vr=np.random.default_rng(1016000+seed)
    temperature=.0001 if mode=='prob_both' else 0.;selection_temperature=0. if mode=='rms' else .0001;ar=np.random.default_rng(1017000+seed)
    cfg=dict(experiment='E101-probabilistic-selection',selection_temperature=selection_temperature,guard_temperature=temperature,parent=str(parent),parent_sha256=sha(parent),inherited_learning_budget_seconds=3765.1317403898574,mode=mode,activation=activation,seed=seed,seconds=seconds,radius=radius,batch=batch,test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);best=v['loss'];beststep=0;checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    uphill_accepted=guarded_proposals=selection_nonimproving=stay_selections=0
    step=accepted=work=changes=0;last_eval=0;hist=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)]
    sync();start=time.perf_counter()
    while True:
        su,u=map(float,ar.random(2))
        step+=1;l=(step-1)%16;ids=dr.choice(len(x),3*batch,replace=False);pi,si,gi=ids[:batch],ids[batch:2*batch],ids[2*batch:]
        targets=engines[l].propose(c,s,x[pi],y[pi],vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
        work+=batch*16+2*SHAPES[l][0]*batch*(15-l)
        ls=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=choose_candidate(ls,selection_temperature,su);work+=7*batch*16
        local=targets[k];n=int((local!=base).sum());assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and n<=KS[k]
        stay_selections+=int(n==0)
        if n:
            selection_nonimproving+=int(ls[k]>=ls[0])
            gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*batch*16
            guarded_proposals+=1;delta=float(gl[1]-gl[0])
            if accept_guard(delta,temperature,u):
                c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n;uphill_accepted+=int(delta>=0)
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=seconds:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            print('E101',mode,seed,round(elapsed,1),v['accuracy'],flush=True)
        if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state,acceptance_rng=ar.bit_generator.state,evidence=[e.state_dict() for e in engines] )
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
    dump(out/'summary.json',dict(status='complete',config=cfg,guarded_proposals=guarded_proposals,uphill_accepted=uphill_accepted,selection_nonimproving=selection_nonimproving,stay_selections=stay_selections,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,audit_seconds=audit_seconds,test_evaluations=0))
    del engines,select,guard;gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def main():
    import argparse,ast,hashlib
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=0);parser.add_argument('--modes',nargs='+',default=['rms','prob_select','prob_both']);args=parser.parse_args()
    assert json.loads((HERE/'results/e71-v60-20260920/FINAL_STATUS.json').read_text())['status']=='failed_matched_ste_seed'
    assert json.loads((HERE/'results/e100-v60-20260921/FINAL_DECISION.json').read_text())['status'] in ['failed_short_screen','failed_resampling']
    assert json.loads((HERE/'stochastic_guard_cpu_audit.json').read_text())['passed']
    assert json.loads((HERE/'probabilistic_selection_cpu_audit.json').read_text())['passed']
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
    for name in ['E101_PROB_SELECTION_PROTOCOL.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:
        q=src/name
        if q.exists():assert q.read_bytes()==(HERE/name).read_bytes()
        else:q.write_bytes((HERE/name).read_bytes())
    setup(args.seed);started=time.perf_counter();data=datasets();sync();dump(ROOT/f'data-s{args.seed}.json',dict(seconds=time.perf_counter()-started))
    for mode in args.modes:train(mode,data,args.seed)
    dump(ROOT/f'FINISHED-s{args.seed}.json',dict(status='complete',modes=args.modes,seconds_per_run=30,test_evaluations=0))
if __name__=='__main__':main()
