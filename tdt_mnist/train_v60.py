"""E34: timed from-scratch pilots, graph-accelerated forward-only proposals."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import experiment_v59 as old
from experiment_v60 import ROOT,trace,suffix,sync
from experiment_v59 import SHAPES,OFF,N,SIZES,setup,initial,datasets,matrices,evaluate,checkpoint,dump,choose,CandidateEvaluator

class OutputEngine:
    def __init__(self,layer,radius=.05,k=8):
        self.layer=layer;self.radius=radius;self.k=k
        self.codes=torch.zeros(N,dtype=torch.int8,device='cuda');self.scales=initial(0)[1].cuda()
        self.x=torch.zeros(128,90,device='cuda');self.y=torch.zeros(128,dtype=torch.long,device='cuda')
        self.directions=torch.ones(16,128,SHAPES[layer][0],device='cuda')
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.run()
        torch.cuda.current_stream().wait_stream(stream);sync()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.output=self.run()
    def run(self):
        l=self.layer;m=matrices(self.codes,self.scales);t=trace(self.x,m);z=t['outputs'][l]
        eps=self.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1);estimate=torch.zeros_like(z)
        for j in range(16):
            v=self.directions[j]
            lp=F.cross_entropy(suffix(z+eps*v,l,t,m),self.y,reduction='none')
            lm=F.cross_entropy(suffix(z-eps*v,l,t,m),self.y,reduction='none')
            estimate+=((lp-lm)[:,None]/(2*eps))*v/16
        grad=(estimate.T@t['inputs'][l]/128*self.scales[l]).flatten()
        base=self.codes[OFF[l]:OFF[l+1]].float()
        costs=torch.stack([torch.where(base>-1,-grad,torch.inf),torch.where(base<1,grad,torch.inf)],1)
        values,edge=costs.min(1);idx=torch.argsort(values,stable=True)[:self.k]
        direction=(2*edge[idx].float()-1)*(values[idx]<0)
        result=base.clone();result.scatter_add_(0,idx,direction)
        return result.to(torch.int8)
    def load(self,codes,scales,x,y,rng):
        self.codes.copy_(codes);self.scales.copy_(scales);self.x.copy_(x);self.y.copy_(y)
        dirs=rng.choice([-1.,1.],self.directions.shape).astype(np.float32)
        self.directions.copy_(torch.from_numpy(dirs))
    def propose(self,codes,scales,x,y,rng):
        self.load(codes,scales,x,y,rng);self.graph.replay();return self.output

@torch.no_grad()
def forward_train(method,seed,seconds=600,preflight_only=False):
    setup(seed);data=datasets();train,val,_=data;x,y=train;c,s=initial(seed);c=c.cuda();s=s.cuda()
    cfg=dict(id=f'E34-{method}-s{seed}',seed=seed,method=method,seconds=seconds,gain=.5,batch=128 if method=='output' else 512,ternary_weights=N,layers=16,test_evaluations=0)
    out=ROOT/'runs'/cfg['id']
    if (out/'summary.json').exists():print('SKIP',cfg['id'],flush=True);return
    if out.exists() and not preflight_only:raise RuntimeError('Incomplete run: inspect before retry '+str(out))
    rng=np.random.default_rng(610000+seed);prep=time.perf_counter()
    if method=='output':
        engines=[OutputEngine(l) for l in range(16)];guard=CandidateEvaluator(2,128,.5,sequential=True)
        for engine in engines:
            engine.load(c,s,x[:128],y[:128],rng);eager=engine.run().clone();engine.graph.replay();sync()
            assert torch.equal(eager,engine.output),f'graph mismatch layer{engine.layer}'
            assert bool((engine.output.abs()<=1).all())
        dump(ROOT/f'E34-output-engine-audit-s{seed}.json',dict(passed=True,layers=16,seed=seed,graph_eager_exact=True,test_evaluations=0))
    else:ev=CandidateEvaluator(512,512,.5)
    prep_seconds=time.perf_counter()-prep
    if preflight_only:print('E34 PREFLIGHT PASS',prep_seconds,flush=True);return
    out.mkdir(parents=True);dump(out/'config.json',cfg);(out/'source.py').write_bytes(Path(__file__).read_bytes())
    v=evaluate(c,s,val,.5);best=v['loss'];best_step=0;checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    scale=.02;step=0;fires=0;accepted_count=0;layer_examples=0;full_examples=0;milestones=[];history=[]
    sync();started=time.perf_counter();last_eval=0;pending=[z for z in [30,120,600] if z<=seconds]
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['step','seconds','val_loss','val_accuracy','best_val_loss','fires','accepted_updates','layer_examples','full_examples']);w.writeheader()
        while True:
            step+=1
            if method=='output':
                layer=(step-1)%16;engine=engines[layer];ix=rng.integers(len(x),size=128);local=engine.propose(c,s,x[ix],y[ix],rng)
                base=c[OFF[layer]:OFF[layer+1]];changed=bool((local!=base).any());layer_examples+=128*16+32*128*(15-layer);full_examples+=128
                if changed:
                    indices=np.arange(OFF[layer],OFF[layer+1]);targets=torch.stack([base,local]).cpu().numpy();gb=rng.integers(len(x),size=128)
                    losses=guard.losses(c,s,indices,targets,x,y,np.tile(gb,(2,1)));layer_examples+=256*16;full_examples+=256
                    if losses[1]<losses[0]:fires+=int((local!=base).sum());c[OFF[layer]:OFF[layer+1]]=local;accepted_count+=1
            else:
                indices=rng.choice(N,128,False);cur=c[indices].cpu().numpy();edges=np.where(cur[None,:]==0,rng.integers(2,size=(256,128)),np.where(cur[None,:]==-1,0,1));phi=2*rng.integers(2,size=(256,128))-1
                target=np.empty((512,128),np.int8);target[0::2]=np.where(phi>0,edges,edges-1);target[1::2]=np.where(phi>0,edges-1,edges)
                batch=np.repeat(rng.integers(len(x),size=(256,512)),2,axis=0);loss=ev.losses(c,s,indices,target,x,y,batch);diff=loss[0::2]-loss[1::2];sig=-diff[:,None]*phi/scale;votes=np.sign(sig)*(rng.random(sig.shape)<np.minimum(abs(sig),1));cnt=np.stack([(edges==e).sum(0) for e in [0,1]],1).astype(np.int32);evidence=np.zeros((128,2))
                for t in range(256):evidence[np.arange(128),edges[t]]=np.clip(evidence[np.arange(128),edges[t]]+votes[t],-127,127)
                local=choose(cur,evidence,cnt,16,16,scale);scale=max(1e-5,.9*scale+.1*float(np.partition(abs(diff),128)[128]));fires+=int((local!=cur).sum());accepted_count+=int((local!=cur).any());c[indices]=torch.as_tensor(local,device='cuda');layer_examples+=512*512*16;full_examples+=512*512
            assert bool((c.abs()<=1).all());sync();elapsed=time.perf_counter()-started
            crossed=pending and elapsed>=pending[0]
            if elapsed-last_eval>=5 or crossed or elapsed>=seconds:
                v=evaluate(c,s,val,.5)
                if v['loss']<best-1e-7:best=v['loss'];best_step=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
                row=dict(step=step,seconds=elapsed,val_loss=v['loss'],val_accuracy=v['accuracy'],best_val_loss=best,fires=fires,accepted_updates=accepted_count,layer_examples=layer_examples,full_examples=full_examples)
                w.writerow(row);f.flush();history.append(row);dump(out/'progress.json',row);last_eval=elapsed
                while pending and elapsed>=pending[0]:
                    threshold=pending.pop(0);milestones.append(dict(budget_seconds=threshold,**row));checkpoint(out/f'budget-{threshold}.pt',c,s,cfg,step,validation=v)
                print(cfg['id'],step,round(elapsed,1),f"val={v['accuracy']:.4f}",flush=True)
            if elapsed>=seconds:break
    checkpoint(out/'last.pt',c,s,cfg,step,validation=v,rng=rng.bit_generator.state,signal_scale=scale)
    ck=torch.load(out/'best.pt',weights_only=False);verified=evaluate(ck['codes'],ck['scales'],val,.5);assert abs(verified['loss']-best)<1e-7
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=verified,best_step=best_step,final_validation=v,steps=step,loop_seconds=time.perf_counter()-started,preparation_seconds=prep_seconds,milestones=milestones,layer_examples=layer_examples,train_forward_examples=full_examples,total_fires=fires,test_evaluations=0))
    print('COMPLETE',cfg['id'],verified,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['output','c8','ste'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--seconds',type=float,default=600);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    if a.method=='ste':
        old.ROOT=ROOT;cfg=dict(id=f'E34-ste-s{a.seed}',family='bp',seed=a.seed,gain=.5,lr=.003,scale_mode='fixed',epochs=100,batch=128)
        if not (ROOT/'runs'/cfg['id']/'summary.json').exists():old.train_bp(cfg)
    else:forward_train(a.method,a.seed,a.seconds,a.preflight_only)
if __name__=='__main__':main()
