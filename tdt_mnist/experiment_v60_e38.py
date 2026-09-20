"""E38 registered acquisition and paired output-layer diagnostics."""
import csv,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,matrices,forward,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import trace,suffix,projected,sync
from train_v60 import OutputEngine
ROOT=HERE/'results/e38-v60-20260920'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@torch.no_grad()
def acquire(seed,data,engines,guard):
    out=ROOT/'states'/f's{seed}'
    if (out/'FINISHED.json').exists():return
    if out.exists():raise RuntimeError('Incomplete acquisition; inspect before retry: '+str(out))
    c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0];rng=np.random.default_rng(680000+seed)
    audit_rng=np.random.default_rng(685000+seed)
    for engine in engines:
        engine.load(c,s,x[:128],y[:128],audit_rng);eager=engine.run().clone();engine.graph.replay();sync()
        assert torch.equal(eager,engine.output)
    out.mkdir(parents=True)
    cfg=dict(id=f'E38-baseline-s{seed}',seed=seed,method='all-k8',proposal_batch=128,guard_batch=128,radius=.05,directions=16,budget_seconds=120,test_evaluations=0)
    dump(out/'config.json',cfg);v=evaluate(c,s,data[1],.5)
    checkpoint(out/'initial.pt',c,s,cfg,0,validation=v,seconds=0,layer_examples=0)
    pending=[30,120];step=0;accepted=0;work=0;last_eval=0;history=[]
    sync();start=time.perf_counter()
    while pending:
        step+=1;layer=(step-1)%16;ix=rng.integers(len(x),size=128)
        local=engines[layer].propose(c,s,x[ix],y[ix],rng);base=c[OFF[layer]:OFF[layer+1]]
        assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all())
        work+=128*16+32*128*(15-layer)
        if bool((local!=base).any()):
            gb=rng.integers(len(x),size=128);indices=np.arange(OFF[layer],OFF[layer+1])
            losses=guard.losses(c,s,indices,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gb,(2,1)))
            work+=256*16
            if losses[1]<losses[0]:c[OFF[layer]:OFF[layer+1]]=local;accepted+=1
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=pending[0]:
            v=evaluate(c,s,data[1],.5);last_eval=elapsed
            row=dict(step=step,seconds=elapsed,validation=v,accepted=accepted,layer_examples=work);history.append(row)
            dump(out/'progress.json',row)
            while pending and elapsed>=pending[0]:
                b=pending.pop(0);checkpoint(out/f'budget-{b}.pt',c,s,cfg,step,validation=v,seconds=elapsed,layer_examples=work)
            print('E38 acquisition',seed,step,round(elapsed,1),v['accuracy'],flush=True)
    dump(out/'FINISHED.json',dict(status='complete',graph_eager_layers=16,loop_seconds=time.perf_counter()-start,history=history,test_evaluations=0))
@torch.no_grad()
def diagnose(seed,stage,stage_index,data):
    p=ROOT/'states'/f's{seed}'/('initial.pt' if stage=='initial' else f'budget-{stage}.pt')
    source=sha(p);ck=torch.load(p,map_location='cpu',weights_only=False)
    c,s=ck['codes'].cuda(),ck['scales'].cuda();before=c.clone();m=matrices(c,s)
    verified=evaluate(c,s,data[1],.5);assert abs(verified['loss']-ck['validation']['loss'])<1e-6
    xtrain,ytrain=data[0];dx,dy=data[2]
    tt=trace(xtrain[:32],m);assert torch.equal(tt['logits'],forward(xtrain[:32],m,.5))
    for l in range(16):assert torch.equal(suffix(tt['outputs'][l],l,tt,m),tt['logits'])
    base=c[OFF[15]:OFF[16]].view(SHAPES[15]).float()
    records=[]
    for repeat in range(32):
        out=ROOT/'diagnostics'/f'{stage}-s{seed}-r{repeat}.json'
        if out.exists():
            row=json.loads(out.read_text());assert row['checkpoint_sha256']==source;records.append(row);continue
        rng=np.random.default_rng(690000+seed*10000+stage_index*1000+repeat)
        ids=rng.choice(len(xtrain),640,replace=False);pi,gi=ids[:128],ids[128:]
        assert not np.isin(pi,gi).any()
        x,y=xtrain[pi],ytrain[pi];sync();start=time.perf_counter()
        t=trace(x,m);z=t['outputs'][15];eps=.05*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1);est=torch.zeros_like(z)
        for j in range(16):
            v=torch.as_tensor(rng.choice([-1.,1.],z.shape),device='cuda',dtype=z.dtype)
            lp=F.cross_entropy(z+eps*v,y,reduction='none');lm=F.cross_entropy(z-eps*v,y,reduction='none')
            est+=(lp-lm)[:,None]/(2*eps)*v/16
        g=est.T@t['inputs'][15]/128*s[15];d8=projected(base,g,8);d1=projected(base,g,1)
        ds=[d1,d8];mm=[m]
        for d in ds:
            assert bool(((base+d).abs()<=1).all()) and bool((d.abs()<=1).all())
            changed=m.copy();changed[15]=(base+d)*s[15]
            assert all(changed[l] is m[l] for l in range(15));mm.append(changed)
        sync();proposal_seconds=time.perf_counter()-start
        guard_losses=[[],[],[]]
        for offset in range(0,512,128):
            ix=gi[offset:offset+128]
            for j,model in enumerate(mm):guard_losses[j].append(F.cross_entropy(forward(xtrain[ix],model,.5),ytrain[ix],reduction='none'))
        guard_losses=[torch.cat(v) for v in guard_losses]
        # Full diagnostic set, chunked identically for all models; no feedback to proposals/guards.
        diag_sum=[0.,0.]
        for offset in range(0,len(dx),128):
            xx,yy=dx[offset:offset+128],dy[offset:offset+128]
            baseline=F.cross_entropy(forward(xx,m,.5),yy,reduction='none')
            for j in range(2):
                delta=F.cross_entropy(forward(xx,mm[j+1],.5),yy,reduction='none')-baseline
                diag_sum[j]+=float(delta.double().sum())
        comparisons=[]
        for j,k in enumerate([1,8]):
            delta=diag_sum[j]/len(dx)
            for b in [128,512]:
                gd=float((guard_losses[j+1][:b]-guard_losses[0][:b]).mean())
                comparisons.append(dict(k=k,batch=b,guard_delta=gd,diagnostic_delta=delta,accepted=gd<0,guarded_delta=delta if gd<0 else 0.,selection_layer_examples=128*16+2*b*16))
        sync()
        row=dict(seed=seed,stage=stage,repeat=repeat,checkpoint_sha256=source,proposal_indices=pi.tolist(),guard_indices=gi.tolist(),changes=[dict(indices=torch.where(d.flatten()!=0)[0].tolist(),deltas=d.flatten()[d.flatten()!=0].tolist()) for d in ds],comparisons=comparisons,proposal_seconds=proposal_seconds,total_seconds=time.perf_counter()-start,diagnostic_examples=len(dx),evaluation_layer_examples=3*(512+len(dx))*16,test_evaluations=0)
        dump(out,row);records.append(row)
    assert torch.equal(c,before) and sha(p)==source
    dump(ROOT/'audits'/f'{stage}-s{seed}.json',dict(passed=True,validation=verified,checkpoint_sha256=source,source_unchanged=True,hidden_layer_policy_identity=True,reconstruction_layers=16))
    print('E38 diagnosis complete',seed,stage,flush=True)
    return records
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),HERE/'E38_INITIAL_INTERMEDIATE_PROTOCOL.md',HERE/'experiment_v59.py',HERE/'experiment_v60.py',HERE/'train_v60.py',HERE/'activation_quantization.py',HERE/'residual_followup_models.py']
    for p in paths:
        dest=ROOT/'sources'/p.name;dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:dest.write_bytes(p.read_bytes())
    setup();data=datasets();sync();prep=time.perf_counter()
    engines=[OutputEngine(l) for l in range(16)];guard=CandidateEvaluator(2,128,.5,sequential=True);sync()
    dump(ROOT/'manifest.json',dict(seeds=[0,1,2],stages=['initial',30,120],repeats=32,diagnostic_examples=5000,graph_preparation_seconds=time.perf_counter()-prep,torch=torch.__version__,gpu=torch.cuda.get_device_name(),source_hashes={p.name:sha(p) for p in paths},test_evaluations=0))
    for seed in range(3):acquire(seed,data,engines,guard)
    records=[];start=time.perf_counter()
    for seed in range(3):
        for i,stage in enumerate(['initial',30,120]):records.extend(diagnose(seed,stage,i,data))
    groups=[]
    for seed in range(3):
      for stage in ['initial',30,120]:
       rr=[r for r in records if r['seed']==seed and r['stage']==stage]
       for b in [128,512]:
        chosen={k:[next(v for v in r['comparisons'] if v['batch']==b and v['k']==k) for r in rr] for k in [1,8]}
        mean={k:float(np.mean([v['guarded_delta'] for v in chosen[k]])) for k in [1,8]}
        groups.append(dict(seed=seed,stage=stage,batch=b,units=len(rr),k1_mean=mean[1],k8_mean=mean[8],paired_k1_minus_k8=mean[1]-mean[8],k1_acceptance=float(np.mean([v['accepted'] for v in chosen[1]])),k8_acceptance=float(np.mean([v['accepted'] for v in chosen[8]]))))
    assert len(records)==288
    dump(ROOT/'summary.json',dict(groups=groups,units=len(records),comparisons=1152,diagnostic_seconds=time.perf_counter()-start,test_evaluations=0))
    dump(ROOT/'FINISHED.json',dict(status='complete',acquisition_runs=3,units=288,comparisons=1152,test_evaluations=0))
    print('E38 FINISHED',flush=True)
if __name__=='__main__':main()
