"""E129 mixed exact-edge reranking from the common E71 best checkpoint."""
import gc,json,time,csv
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import sync
from experiment_v60_e40 import NestedEngine,KS,sha
from forward_coordinate_engine_v2 import VectorEngine
from row_score_moment_engine import RowScoreMomentEngine
from moment_vector_engine import MomentVectorEngine
from activation_evaluator import ActivationEvaluator,evaluate_activation
from exact_rerank_v60 import mixed_singles,rerank_candidates
from audit_v60_e126 import cpu_audit,audit_exact
ROOT=HERE/'results/e129-v60-20260924'
@torch.no_grad()
def train(mode,data,seed=0,statistics="reset"):
    assert statistics in ["reset","carry"]
    activation="relu"
    batch=8192;radius=.01
    def evaluate(c,s,data,gain):return evaluate_activation(c,s,data,activation)
    seconds=30;out=ROOT/'screen'/f'{mode}-{statistics}-s{seed}'
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete screen '+str(out))
    setup(seed);start=time.perf_counter();pool=torch.cuda.graph_pool_handle()
    engines=[RowScoreMomentEngine(l,batch=batch,radius=radius,activation=activation,pool=pool,power=0) for l in range(16)]
    select=ActivationEvaluator(7,batch,activation=activation);guard=ActivationEvaluator(2,batch,activation=activation);rerank=ActivationEvaluator(33,batch,activation=activation) if mode!='rms' else None;sync();prep=time.perf_counter()-start
    out.mkdir(parents=True)
    parent=HERE/'results/e71-v60-20260920/trajectories/s0/best.pt'
    manifest=json.loads((HERE/'E126_PARENT.json').read_text());assert sha(parent)==manifest['sha256']
    ck=torch.load(parent,map_location='cpu',weights_only=False);c,s=ck['codes'].cuda(),ck['scales'].cuda();x,y=data[0]
    inherited=json.loads((parent.parent/'summary.json').read_text())['loop_seconds']
    audit_start=time.perf_counter()
    from audit_v60_e122 import audit
    audit(engines,select,guard,c,s,x,y,batch,False,out)
    if rerank is not None:audit_exact(engines,rerank,select,guard,c,s,x,y,batch,out)
    audit_seconds=time.perf_counter()-audit_start
    assert all(e.t==0 and not bool(e.first.any()) and not bool(e.second.any()) for e in engines)
    if statistics=='carry':
        from audit_moment_resume import audit_resume
        assert len(ck['evidence'])==16
        for e,st in zip(engines,ck['evidence']):
            e.first.copy_(st['first']);e.second.copy_(st['second']);e.t=st['t']
        audit_resume(engines,ck['evidence'],c,s,x,y,batch,out)
    audit_seconds=time.perf_counter()-audit_start
    initial_t=[e.t for e in engines]
    dr=np.random.default_rng(1265000+seed);vr=np.random.default_rng(1266000+seed)
    cfg=dict(experiment='E129-exact-reranking',row_normalization_power=engines[0].power,original_initialization=False,parent=str(parent),parent_sha256=sha(parent),parent_run_total_learning_seconds=inherited,initialization_seed=0,data_order_seed=seed,statistics_reset=statistics=="reset",statistics=statistics,initial_t=initial_t,mode=mode,activation=activation,seed=seed,seconds=seconds,radius=radius,batch=batch,test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);assert abs(v['loss']-manifest['validation_loss'])<1e-6 and abs(v['accuracy']-manifest['validation_accuracy'])<1e-12;best=v['loss'];beststep=0;checkpoint(out/'initial.pt',c,s,cfg,0,validation=v,evidence=[e.state_dict() for e in engines]);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    step=accepted=work=changes=0;records=[];fixed_scales=s.clone();last_eval=0;hist=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)]
    sync();start=time.perf_counter()
    while True:
        step+=1;l=(step-1)%16;ids=dr.choice(len(x),4*batch,replace=False);pi,ri,si,gi=ids.reshape(4,batch);assert len(np.unique(ids))==4*batch
        targets=engines[l].propose(c,s,x[pi],y[pi],vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
        work+=batch*16+2*SHAPES[l][0]*batch*(15-l)
        detail=dict(step=step,layer=l,mode=mode)
        if rerank is not None:
            singles,shortlist,directions=mixed_singles(base,engines[l].adjusted_score,vr)
            rank_ids=pi if mode=='exact_same' else ri
            single_losses=rerank.losses(c,s,ix,singles.cpu().numpy(),x,y,np.tile(rank_ids,(33,1)))
            targets,order=rerank_candidates(base,shortlist,directions,single_losses)
            work+=33*batch*16
            detail.update(shortlist=shortlist.tolist(),directions=directions.tolist(),single_losses=single_losses.tolist(),reranked_order=order.tolist())

        ls=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(ls.argmin());work+=7*batch*16
        detail.update(selection_losses=ls.tolist(),selected_k=KS[k],accepted=False)
        local=targets[k];n=int((local!=base).sum());assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and n<=KS[k]
        delta_ix=torch.nonzero(local!=base).flatten(); detail['change_indices']=(delta_ix+OFF[l]).cpu().tolist();detail['change_values']=local[delta_ix].cpu().tolist()
        if n:
            gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*batch*16
            detail['guard_losses']=gl.tolist()
            if gl[1]<gl[0]:c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n;detail['accepted']=True
        detail['selected_changes']=n;records.append(detail);assert torch.equal(s,fixed_scales) and bool((c.abs()<=1).all())
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=seconds or step==64:
            v=evaluate(c,s,data[1],.5)
            if step==64:checkpoint(out/'step64.pt',c,s,cfg,step,validation=v,evidence=[e.state_dict() for e in engines])
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            print('E129',mode,statistics,seed,round(elapsed,1),v['accuracy'],flush=True)
        if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state,evidence=[e.state_dict() for e in engines] )
    dump(out/'steps.json',records)
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,audit_seconds=audit_seconds,test_evaluations=0))
    del engines,select,guard,rerank;gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def main():
    import argparse,ast,hashlib
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=0);parser.add_argument('--modes',nargs='+',choices=['rms','exact_same','exact_independent'],default=['rms','exact_same','exact_independent']);args=parser.parse_args()
    assert args.seed in [0,1,2]
    assert json.loads((HERE/'results/e125-v60-20260924/FINAL_STATUS.json').read_text())['status']=='complete'
    assert json.loads((HERE/'results/e125-v60-20260924/FINAL_DECISION.json').read_text())['status']=='history_followup_criterion_not_met'
    assert json.loads((HERE/'row_score_cpu_audit.json').read_text())['passed']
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
    for name in ['E129_STATISTICS_RESET_PROTOCOL.md','E126_PARENT.json','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:
        q=src/name
        if q.exists():assert q.read_bytes()==(HERE/name).read_bytes()
        else:q.write_bytes((HERE/name).read_bytes())
    dump(ROOT/'source_hashes.json',{p.name:sha(p) for p in sorted(src.iterdir())})
    dump(ROOT/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
    dump(ROOT/'cpu_audit.json',cpu_audit())
    setup(args.seed);started=time.perf_counter();data=datasets();sync();dump(ROOT/f'data-s{args.seed}.json',dict(seconds=time.perf_counter()-started))
    for mode in args.modes:
        for statistics in (['carry','reset'] if mode=='exact_same' else ['reset','carry']):train(mode,data,args.seed,statistics)
    dump(ROOT/f'FINISHED-s{args.seed}.json',dict(status='complete',modes=args.modes,seconds_per_run=30,test_evaluations=0))
if __name__=='__main__':main()
