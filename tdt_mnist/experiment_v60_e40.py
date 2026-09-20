"""E40: adaptive finite-update cardinality chosen and confirmed on separate batches."""
import csv,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,SHAPES,N,initial,setup,datasets,matrices,forward,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import trace,suffix,sync
from train_v60 import OutputEngine
ROOT=HERE/'results/e40-v60-20260920'
KS=[0,1,2,4,8,16,32]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class NestedEngine(OutputEngine):
    def run(self):
        l=self.layer;m=matrices(self.codes,self.scales);t=trace(self.x,m);z=t['outputs'][l]
        eps=self.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1);estimate=torch.zeros_like(z)
        for j in range(16):
            v=self.directions[j]
            lp=F.cross_entropy(suffix(z+eps*v,l,t,m),self.y,reduction='none')
            lm=F.cross_entropy(suffix(z-eps*v,l,t,m),self.y,reduction='none')
            estimate+=(lp-lm)[:,None]/(2*eps)*v/16
        g=(estimate.T@t['inputs'][l]/128*self.scales[l]).flatten();base=self.codes[OFF[l]:OFF[l+1]].float()
        costs=torch.stack([torch.where(base>-1,-g,torch.inf),torch.where(base<1,g,torch.inf)],1)
        values,edge=costs.min(1);idx=torch.argsort(values,stable=True)[:32]
        direction=(2*edge[idx].float()-1)*(values[idx]<0)
        result=[]
        for k in KS:
            target=base.clone();target.scatter_add_(0,idx[:k],direction[:k]);result.append(target.to(torch.int8))
        return torch.stack(result)
@torch.no_grad()
def audit(seed,data,engines,select,guard):
    c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0];rng=np.random.default_rng(715000+seed)
    originals=[]
    for l,e in enumerate(engines):
        e.load(c,s,x[:128],y[:128],rng);eager=e.run().clone();e.graph.replay();sync();assert torch.equal(eager,e.output)
        o=OutputEngine(l);o.codes.copy_(c);o.scales.copy_(s);o.x.copy_(e.x);o.y.copy_(e.y);o.directions.copy_(e.directions);o.graph.replay();sync();assert torch.equal(o.output,e.output[4])
        base=c[OFF[l]:OFF[l+1]];previous=torch.zeros_like(base)
        for k,target in zip(KS,e.output):
            d=target-base;assert bool((target.abs()<=1).all()) and bool((d.abs()<=1).all()) and int((d!=0).sum())<=k
            assert bool(((previous==0)|(previous==d)).all());previous=d
        # Keep no original graphs beyond this layer.
        del o
    l=7;e=engines[l];targets=e.output.cpu().numpy();indices=np.arange(OFF[l],OFF[l+1]);ids=np.arange(128,256)
    losses=select.losses(c,s,indices,targets,x,y,np.tile(ids,(7,1)));sync();eager=select.run().cpu().numpy();assert np.array_equal(losses,eager)
    work=matrices(c,s);manual=[]
    for target in targets:
        mm=work.copy();mm[l]=torch.as_tensor(target,device='cuda').view(SHAPES[l]).float()*s[l]
        manual.append(float(F.cross_entropy(forward(x[ids],mm,.5),y[ids])))
    assert np.max(np.abs(losses-manual))<1e-6
    gl=guard.losses(c,s,indices,targets[[0,4]],x,y,np.tile(ids,(2,1)));assert np.max(np.abs(gl-losses[[0,4]]))<1e-6
    assert torch.equal(c.cpu(),initial(seed)[0])
    dump(ROOT/'audits'/f's{seed}.json',dict(passed=True,graph_eager_layers=16,k8_matches_original_layers=16,nested_legal_candidates=True,selection_graph_eager_exact=True,selection_full_forward_max_abs=float(np.max(np.abs(losses-manual))),confirmation_matches=True,test_evaluations=0))
@torch.no_grad()
def train(seed,method,data,engines,select,guard):
    out=ROOT/'trajectories'/f'{method}-s{seed}'
    if out.exists():raise RuntimeError('Existing run: inspect before retry '+str(out))
    out.mkdir(parents=True);c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0];rng=np.random.default_rng(710000+seed)
    cfg=dict(id=f'E40-{method}-s{seed}',seed=seed,method=method,seconds=120,ks=KS,proposal_batch=128,selection_batch=128 if method=='adaptive' else 0,confirmation_batch=128,radius=.05,directions=16,test_evaluations=0)
    dump(out/'config.json',cfg);v=evaluate(c,s,data[1],.5);best=v['loss'];best_step=0
    checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    counts=dict(accepted=0,changes=0,layer_examples=0,selection_stay=0,guard_rejected=0)
    hist=[dict(step=0,seconds=0.,val_loss=v['loss'],val_accuracy=v['accuracy'],**counts)]
    selected=np.zeros((3,16,7),dtype=np.int64);accepted=np.zeros_like(selected)
    step=0;last_eval=0;pending=[30,60,120];sync();start=time.perf_counter()
    while pending:
        step+=1;l=(step-1)%16;elapsed_before=time.perf_counter()-start;bucket=0 if elapsed_before<30 else 1 if elapsed_before<60 else 2
        ids=rng.choice(len(x),384,replace=False);pi,si,gi=ids[:128],ids[128:256],ids[256:]
        targets=engines[l].propose(c,s,x[pi],y[pi],rng);indices=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
        counts['layer_examples']+=128*16+32*128*(15-l)
        if method=='adaptive':
            loss=select.losses(c,s,indices,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));choice=int(loss.argmin());counts['layer_examples']+=7*128*16
        else:choice=4
        selected[bucket,l,choice]+=1;local=targets[choice];changed=int((local!=base).sum())
        assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and changed<=KS[choice]
        if changed:
            gl=guard.losses(c,s,indices,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));counts['layer_examples']+=256*16
            if gl[1]<gl[0]:
                c[OFF[l]:OFF[l+1]]=local;counts['accepted']+=1;counts['changes']+=changed;accepted[bucket,l,choice]+=1
            else:counts['guard_rejected']+=1
        else:counts['selection_stay']+=1
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or elapsed>=pending[0]:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];best_step=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,val_loss=v['loss'],val_accuracy=v['accuracy'],**counts);hist.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            while pending and elapsed>=pending[0]:
                b=pending.pop(0);checkpoint(out/f'budget-{b}.pt',c,s,cfg,step,validation=v,seconds=elapsed,rng=rng.bit_generator.state)
            print('E40',method,seed,step,round(elapsed,1),f"val={v['accuracy']:.4f}",flush=True)
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,rng=rng.bit_generator.state)
    loop_seconds=time.perf_counter()-start
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False);fv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(fv['loss']-v['loss'])<1e-6
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=bv,best_step=best_step,final_validation=fv,steps=step,loop_seconds=loop_seconds,counts=counts,chosen_k_by_time_layer=selected.tolist(),accepted_k_by_time_layer=accepted.tolist(),time_buckets=['0-30','30-60','60-120'],best_sha256=sha(out/'best.pt'),test_evaluations=0))
    print('E40 RUN COMPLETE',seed,method,flush=True)
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'FINISHED.json').exists():print('already complete');return
    paths=[Path(__file__),HERE/'E40_ADAPTIVE_CARDINALITY_PROTOCOL.md',HERE/'experiment_v59.py',HERE/'experiment_v60.py',HERE/'train_v60.py',HERE/'activation_quantization.py',HERE/'residual_followup_models.py']
    for p in paths:
        dest=ROOT/'sources'/p.name;dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:dest.write_bytes(p.read_bytes())
    setup();data=datasets();sync();start=time.perf_counter();engines=[NestedEngine(l) for l in range(16)];select=CandidateEvaluator(7,128,.5,sequential=True);guard=CandidateEvaluator(2,128,.5,sequential=True);sync()
    dump(ROOT/'manifest.json',dict(seeds=[0,1,2],methods=['baseline','adaptive'],seconds=120,ks=KS,torch=torch.__version__,gpu=torch.cuda.get_device_name(),graph_preparation_seconds=time.perf_counter()-start,source_hashes={p.name:sha(p) for p in paths},test_evaluations=0))
    for seed in range(3):
        audit(seed,data,engines,select,guard)
        for method in (['baseline','adaptive'] if seed%2==0 else ['adaptive','baseline']):train(seed,method,data,engines,select,guard)
    dump(ROOT/'FINISHED.json',dict(status='complete',runs=6,test_evaluations=0));print('E40 FINISHED',flush=True)
if __name__=='__main__':main()
