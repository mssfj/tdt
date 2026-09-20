"""E39 fixed-budget paired delayed-k1 learning experiment."""
import copy,json,time,hashlib,csv
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,initial,setup,datasets,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import sync
from train_v60 import OutputEngine
ROOT=HERE/'results/e39-v60-20260920'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tensor_sha(c):return hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest()
def rng_sha(r):return hashlib.sha256(json.dumps(r.bit_generator.state,sort_keys=True).encode()).hexdigest()
@torch.no_grad()
def phase(seed,method,c,s,rng,step,offset,budget,data,engines,k1,guard,start_best,prior_history,prior_counts):
    out=ROOT/'trajectories'/f'{method}-s{seed}'
    if out.exists():raise RuntimeError('Existing phase; inspect instead of restarting '+str(out))
    out.mkdir(parents=True);x,y=data[0]
    cfg=dict(id=f'E39-{method}-s{seed}',seed=seed,method=method,budget_seconds=budget,offset_seconds=offset,proposal_batch=128,guard_batch=128,radius=.05,directions=16,test_evaluations=0)
    dump(out/'config.json',cfg)
    start_state=dict(codes_sha256=tensor_sha(c),rng_sha256=rng_sha(rng),step=step)
    dump(out/'start.json',start_state)
    bc,bs,bv,best_step=start_best;best=bv['loss'];checkpoint(out/'best.pt',bc,bs,cfg,best_step,validation=bv)
    checkpoint(out/'start.pt',c,s,cfg,step,rng=rng.bit_generator.state)
    counts=prior_counts.copy();history=list(prior_history);last_eval=offset;first_output_k1=None
    sync();started=time.perf_counter()
    while True:
        step+=1;layer=(step-1)%16;use_k1=method=='switch' and layer==15;engine=k1 if use_k1 else engines[layer]
        ix=rng.integers(len(x),size=128);local=engine.propose(c,s,x[ix],y[ix],rng)
        gb=rng.integers(len(x),size=128) # unconditional: preserve paired stream at matched steps
        base=c[OFF[layer]:OFF[layer+1]];changed=int((local!=base).sum())
        assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all())
        assert changed<=(1 if use_k1 else 8)
        counts['layer_examples']+=128*16+32*128*(15-layer)
        if use_k1:
            counts['output_k1_steps']+=1
            if first_output_k1 is None:first_output_k1=step
        if changed:
            targets=torch.stack([base,local]).cpu().numpy();indices=np.arange(OFF[layer],OFF[layer+1])
            loss=guard.losses(c,s,indices,targets,x,y,np.tile(gb,(2,1)));counts['layer_examples']+=256*16
            if loss[1]<loss[0]:c[OFF[layer]:OFF[layer+1]]=local;counts['accepted']+=1;counts['changes']+=changed
        sync();elapsed=offset+time.perf_counter()-started
        if elapsed-last_eval>=5 or elapsed>=budget:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:
                best=v['loss'];best_step=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,val_loss=v['loss'],val_accuracy=v['accuracy'],**counts)
            history.append(row);dump(out/'progress.json',row);last_eval=elapsed
            print('E39',method,seed,step,round(elapsed,1),f"val={v['accuracy']:.4f}",flush=True)
        if elapsed>=budget:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,rng=rng.bit_generator.state,seconds=elapsed,counts=counts)
    actual=offset+time.perf_counter()-started
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    verified=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(verified['loss']-best)<1e-6
    last=torch.load(out/'last.pt',map_location='cpu',weights_only=False);final=evaluate(last['codes'],last['scales'],data[1],.5);assert abs(final['loss']-v['loss'])<1e-6
    summary=dict(status='complete',config=cfg,start=start_state,best_validation=verified,best_step=best_step,final_validation=final,final_step=step,nominal_budget=budget,charged_loop_seconds=actual,physical_loop_seconds=actual-offset,counts=counts,first_output_k1_step=first_output_k1,best_sha256=sha(out/'best.pt'),last_sha256=sha(out/'last.pt'),test_evaluations=0)
    dump(out/'summary.json',summary)
    return c.clone(),s.clone(),copy.deepcopy(rng.bit_generator.state),step,actual,(ck['codes'],ck['scales'],verified,best_step),history,counts
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'FINISHED.json').exists():print('E39 already complete');return
    sources=[Path(__file__),HERE/'E39_SWITCH_LEARNING_PROTOCOL.md',HERE/'experiment_v59.py',HERE/'experiment_v60.py',HERE/'train_v60.py',HERE/'activation_quantization.py',HERE/'residual_followup_models.py']
    for p in sources:
        dest=ROOT/'sources'/p.name;dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:dest.write_bytes(p.read_bytes())
    setup();data=datasets();sync();start=time.perf_counter()
    engines=[OutputEngine(l) for l in range(16)];k1=OutputEngine(15,k=1);guard=CandidateEvaluator(2,128,.5,sequential=True);sync()
    dump(ROOT/'manifest.json',dict(seeds=[0,1,2],switch_nominal_seconds=30,total_seconds=120,graph_preparation_seconds=time.perf_counter()-start,torch=torch.__version__,gpu=torch.cuda.get_device_name(),source_hashes={p.name:sha(p) for p in sources},test_evaluations=0))
    for seed in range(3):
        c,s=initial(seed);c,s=c.cuda(),s.cuda();audit=np.random.default_rng(705000+seed)
        for engine in engines+[k1]:
            engine.load(c,s,data[0][0][:128],data[0][1][:128],audit);eager=engine.run().clone();engine.graph.replay();sync();assert torch.equal(eager,engine.output)
        # identical directions: k1 legal subset of k8
        k1.directions.copy_(engines[15].directions);k1.graph.replay();engines[15].graph.replay();sync()
        d1=k1.output-c[OFF[15]:OFF[16]];d8=engines[15].output-c[OFF[15]:OFF[16]]
        assert bool(((d1==0)|(d1==d8)).all())
        dump(ROOT/'audits'/f's{seed}.json',dict(graph_eager_k8_layers=16,graph_eager_output_k1=True,k1_subset_k8=True))
        v=evaluate(c,s,data[1],.5);rng=np.random.default_rng(700000+seed)
        counts=dict(layer_examples=0,accepted=0,changes=0,output_k1_steps=0)
        history=[dict(step=0,seconds=0.,val_loss=v['loss'],val_accuracy=v['accuracy'],**counts)]
        prefix=phase(seed,'prefix',c,s,rng,0,0,30,data,engines,k1,guard,(c.clone(),s.clone(),v,0),history,counts)
        pc,ps,rs,step,offset,best,hist,cnt=prefix
        prefix_path=ROOT/'trajectories'/f'prefix-s{seed}'/'last.pt';ph=sha(prefix_path)
        for method in (['baseline','switch'] if seed%2==0 else ['switch','baseline']):
            branch_rng=np.random.default_rng();branch_rng.bit_generator.state=copy.deepcopy(rs)
            phase(seed,method,pc.clone(),ps.clone(),branch_rng,step,offset,120,data,engines,k1,guard,best,hist,cnt)
            assert sha(prefix_path)==ph
        a=json.loads((ROOT/'trajectories'/f'baseline-s{seed}'/'start.json').read_text());b=json.loads((ROOT/'trajectories'/f'switch-s{seed}'/'start.json').read_text());assert a==b
        print('E39 PAIR COMPLETE',seed,flush=True)
    dump(ROOT/'FINISHED.json',dict(status='complete',seeds=3,prefixes=3,branches=6,test_evaluations=0))
    print('E39 FINISHED',flush=True)
if __name__=='__main__':main()
