"""E42 finite-candidate classification-aware selection screen."""
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,matrices,forward,evaluate,checkpoint,dump,CandidateEvaluator
from experiment_v60 import sync
from experiment_v60_e40 import NestedEngine,KS
ROOT=HERE/'results/e42-v60-20260920'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(z,y):
    correct=z.gather(1,y[:,None]).squeeze(1)
    other=z.masked_fill(F.one_hot(y,10).bool(),-torch.inf).max(1).values
    return torch.stack([F.cross_entropy(z,y),(z.argmax(1)!=y).float().sum(),F.softplus(other-correct).mean()])
class StatsEvaluator(CandidateEvaluator):
    def run(self):
        outputs=[]
        for j in range(self.p):
            mats=[self.weights[j,OFF[i]:OFF[i+1]].view(shape) for i,shape in enumerate(SHAPES)]
            outputs.append(stats(forward(self.x[j],mats,.5),self.y[j]))
        return torch.stack(outputs)
def choose(values,method):
    if method=='error':return int(np.lexsort((np.arange(len(values)),values[:,0],values[:,1]))[0])
    return int(values[:,2 if method=='margin' else 0].argmin())
def improves(values,method):
    if method=='error':return bool(values[1,1]<values[0,1] or (values[1,1]==values[0,1] and values[1,0]<values[0,0]))
    j=2 if method=='margin' else 0
    return bool(values[1,j]<values[0,j])
@torch.no_grad()
def audit(seed,data,engines,selection,guard):
    c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0];rng=np.random.default_rng(735000+seed);errs=[]
    for l,e in enumerate(engines):
        e.load(c,s,x[:128],y[:128],rng);expected=e.run().clone();e.graph.replay();sync();assert torch.equal(expected,e.output)
        ix=np.arange(OFF[l],OFF[l+1]);ids=np.arange(128,256);targets=e.output.cpu().numpy()
        actual=selection.losses(c,s,ix,targets,x,y,np.tile(ids,(7,1)));eager=selection.run().cpu().numpy();assert np.array_equal(actual,eager)
        m=matrices(c,s);manual=[]
        for target in targets:
            mm=m.copy();mm[l]=torch.as_tensor(target,device='cuda').view(SHAPES[l]).float()*s[l];manual.append(stats(forward(x[ids],mm,.5),y[ids]).cpu().numpy())
        err=float(np.max(abs(actual-np.array(manual))));assert err<1e-6;errs.append(err)
        confirm=guard.losses(c,s,ix,targets[[0,4]],x,y,np.tile(ids,(2,1)));assert np.max(abs(confirm-actual[[0,4]]))<1e-6
    dump(ROOT/'audits'/f's{seed}.json',dict(passed=True,layers=16,stats_full_forward_errors=errs,test_evaluations=0))
@torch.no_grad()
def train(seed,method,seconds,data,engines,selection,guard):
    out=ROOT/'trajectories'/f'{method}-s{seed}'
    if (out/'summary.json').exists():return
    if out.exists():raise RuntimeError('Incomplete run '+str(out))
    out.mkdir(parents=True);c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0];rng=np.random.default_rng(730000+seed)
    cfg=dict(experiment='E42',method=method,seed=seed,seconds=seconds,test_evaluations=0);dump(out/'config.json',cfg)
    v=evaluate(c,s,data[1],.5);best=v['loss'];beststep=0
    checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    work=accepted=changes=step=0;history=[dict(step=0,seconds=0.,accuracy=v['accuracy'],loss=v['loss'],work=0,accepted=0,changes=0)];last_eval=0;pending=[b for b in [30,60,120] if b<=seconds]
    sync();start=time.perf_counter()
    while True:
        step+=1;l=(step-1)%16;ids=rng.choice(len(x),384,replace=False);pi,si,gi=ids[:128],ids[128:256],ids[256:]
        targets=engines[l].propose(c,s,x[pi],y[pi],rng);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]];work+=128*16+32*128*(15-l)
        if method=='baseline':k=4
        else:
            values=selection.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=choose(values,method);work+=7*128*16
        local=targets[k];n=int((local!=base).sum());assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and n<=KS[k]
        if n:
            values=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=256*16
            if improves(values,method):c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n
        sync();elapsed=time.perf_counter()-start
        if elapsed-last_eval>=5 or (pending and elapsed>=pending[0]) or elapsed>=seconds:
            v=evaluate(c,s,data[1],.5)
            if v['loss']<best-1e-7:best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
            row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],work=work,accepted=accepted,changes=changes);history.append(row);last_eval=elapsed;dump(out/'progress.json',row)
            while pending and elapsed>=pending[0]:checkpoint(out/f'budget-{pending.pop(0)}.pt',c,s,cfg,step,validation=v)
            print('E42',seed,method,round(elapsed,1),v['accuracy'],flush=True)
        if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,rng=rng.bit_generator.state);loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(bv['loss']-best)<1e-6
    ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False);fv=evaluate(ck['codes'],ck['scales'],data[1],.5);assert abs(fv['loss']-v['loss'])<1e-6
    with (out/'metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=bv,final_validation=fv,best_step=beststep,steps=step,loop_seconds=loop,work=work,accepted=accepted,changes=changes,test_evaluations=0))
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),HERE/'E42_CLASSIFICATION_SELECTION_PROTOCOL.md',HERE/'ADOPTION_PROTOCOL.md',HERE/'experiment_v60_e40.py',HERE/'experiment_v59.py',HERE/'experiment_v60.py',HERE/'train_v60.py',HERE/'activation_quantization.py',HERE/'residual_followup_models.py']
    for p in paths:
        q=ROOT/'sources'/p.name;q.parent.mkdir(exist_ok=True)
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();data=datasets();engines=[NestedEngine(l) for l in range(16)];selection=StatsEvaluator(7,128,.5,sequential=True);guard=StatsEvaluator(2,128,.5,sequential=True)
    dump(ROOT/'manifest.json',dict(seeds=[0,1,2],methods=['baseline','ce','error','margin'],seconds=60,torch=torch.__version__,gpu=torch.cuda.get_device_name(),source_hashes={p.name:sha(p) for p in paths},test_evaluations=0))
    for seed in range(3):
        audit(seed,data,engines,selection,guard)
        methods=['baseline','ce','error','margin'];methods=methods[seed:]+methods[:seed]
        for method in methods:train(seed,method,60,data,engines,selection,guard)
    dump(ROOT/'FINISHED.json',dict(status='complete',runs=12,test_evaluations=0));print('E42 FINISHED',flush=True)
if __name__=='__main__':main()
