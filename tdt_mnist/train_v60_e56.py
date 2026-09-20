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
from classification_objective_v60 import ClassificationEngine as DirectEngine,ClassificationEvaluator
from full_training_evaluator import FullTrainingEvaluator
ROOT=HERE/'results/e56-v60-20260920'
@torch.no_grad()
def train(mode,data):
    activation="silu"
    error_weight=float(mode.split("error")[1].split("-")[0])
    batch=8192;full=True;use_full=mode.startswith("fulltrain");min_gain=0. if mode.endswith("zero") else 1e-5
    def evaluate(c,s,data,gain):return evaluate_activation(c,s,data,activation)
    seed=0;seconds=30;out=ROOT/'screen'/mode
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete screen '+str(out))
    setup();start=time.perf_counter()
    pool=torch.cuda.graph_pool_handle()
    engines=[DirectEngine(l,batch=batch,count=64,activation=activation,full_state=full,pool=pool,min_gain=min_gain,error_weight=error_weight) for l in range(16)]
    select=ClassificationEvaluator(7,batch,error_weight=error_weight);guard=ClassificationEvaluator(2,batch,error_weight=error_weight);sync();prep=time.perf_counter()-start
    out.mkdir(parents=True);parent=HERE/'results/e48-v60-20260920/trajectories/s0/best.pt';ck=torch.load(parent,map_location='cpu',weights_only=False);c,s=ck['codes'].cuda(),ck['scales'].cuda();x,y=data[0]
    from audit_classification import audit
    audit(engines,select,guard,c,s,x,y,batch,full,out)
    dr=np.random.default_rng(770000);vr=np.random.default_rng(771000)
    cfg=dict(experiment='E56-classification',mode=mode,activation=activation,seed=seed,seconds=seconds,batch=batch,full_state=full,parent=str(parent),parent_sha256=sha(parent),inherited_learning_seconds=5836.029846827034,edge_min_gain=min_gain,full_training_selection=use_full,error_weight=error_weight,training_objective="CE+lambda*error_rate",test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);best=v['loss'];beststep=0;checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    step=accepted=work=changes=0;last_eval=0;hist=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)]
    sync();start=time.perf_counter()
    while True:
        step+=1;l=(step-1)%16;ids=dr.choice(len(x),3*batch,replace=False);pi,si,gi=ids[:batch],ids[batch:2*batch],ids[2*batch:]
        targets=engines[l].propose(c,s,x,y,vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
        work+=len(x)*16+128*len(x)*(16-l)
        ls=select.full_losses(c,s,ix,targets.cpu().numpy(),x,y) if use_full else select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(ls.argmin());work+=7*(len(x) if use_full else batch)*16
        local=targets[k];n=int((local!=base).sum());assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=(2 if full else 1)).all()) and n<=KS[k]
        if n:
            if use_full:accept=bool(ls[k]<ls[0]-1e-7)
            else:
                gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*batch*16;accept=bool(gl[1]<gl[0])
            if accept:c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=seconds:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            print('E56',mode,round(elapsed,1),v['accuracy'],flush=True)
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
    plan=HERE/'E56_CLASSIFICATION_OBJECTIVE_PROTOCOL.md';assert plan.exists()
    for p in [Path(__file__),plan,HERE/'SEARCH_BUDGET_AMENDMENT.md',HERE/'activation_evaluator.py',HERE/'forward_coordinate_engine_v2.py',HERE/'suffix_direct_engine_v4.py',HERE/'full_batch_exact_engine.py',HERE/'exact_suffix_direct_engine.py',HERE/'audit_exact_suffix.py',HERE/'audit_full_exact.py',HERE/'classification_objective_v60.py',HERE/'audit_classification.py',HERE/'audit_full_training.py',HERE/'full_training_evaluator.py']:
        q=ROOT/'sources'/p.name
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();data=datasets()
    assert json.loads((HERE/'results/e48-v60-20260920/FINAL_STATUS.json').read_text())['status']=='failed_matched_seed'
    for mode in ['fulltrain-error1-zero','fulltrain-error10-zero']:train(mode,data)
    dump(ROOT/'SCREEN_FINISHED.json',dict(status='complete',runs=2,seconds_per_run=30,test_evaluations=0))
if __name__=='__main__':main()
