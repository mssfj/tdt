"""E43 scalar/vector finite-difference audit and synchronized proposal throughput."""
import json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,matrices,dump
from experiment_v60 import trace,suffix,sync
from experiment_v60_e40 import NestedEngine,sha
from forward_coordinate_engine_v2 import VectorEngine,stable_suffix
ROOT=HERE/'results/e43r2-v60-20260920'
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),HERE/'forward_coordinate_engine_v2.py',HERE/'E43R2_STABLE_SURROGATE_PROTOCOL.md',HERE/'ADOPTION_DIRECT_EDGE_AMENDMENT.md',HERE/'experiment_v60_e40.py',HERE/'experiment_v59.py',HERE/'experiment_v60.py',HERE/'train_v60.py',HERE/'activation_quantization.py',HERE/'residual_followup_models.py']
    for p in paths:
        dest=ROOT/'sources'/p.name;dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:dest.write_bytes(p.read_bytes())
    setup();data=datasets();x,y=data[0][0][:128],data[0][1][:128];rng=np.random.default_rng(740000)
    ckpath=HERE/'results/e39-v60-20260920/trajectories/baseline-s0/last.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    states=[('initial',*initial(0)),('trained',ck['codes'],ck['scales'])];records=[]
    for layer in range(16):
        serial=NestedEngine(layer);basis=VectorEngine(layer,mode='basis');random=VectorEngine(layer,mode='random')
        for stage,c,s in states:
            c,s=c.cuda(),s.cuda();m=matrices(c,s);t=trace(x,m);z=t['outputs'][layer];eps=.05*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
            for name,e in [('basis',basis),('random',random)]:
                e.load(c,s,x,y,rng);expected,eg=e.run();expected,eg=expected.clone(),eg.clone();e.graph.replay();sync();assert torch.equal(expected,e.output) and torch.equal(eg,e.gradient)
                directions=e.basis if name=='basis' else e.directions
                estimate=torch.zeros_like(z)
                for j,v in enumerate(directions):
                    lp=F.cross_entropy(stable_suffix(z+eps*v,layer,t,m),y,reduction='none');lm=F.cross_entropy(stable_suffix(z-eps*v,layer,t,m),y,reduction='none')
                    delta=(lp-lm)/(2*eps[:,0])
                    if name=='basis':estimate[:,j]=delta
                    else:estimate+=delta[:,None]*v/16
                g=(estimate.T@t['inputs'][layer]/128*s[layer]).flatten()
                diff=e.gradient-g;rel=float(diff.norm()/g.norm().clamp_min(1e-12));maximum=float(diff.abs().max());assert rel<=.01,(stage,layer,name,rel,maximum)
                base=c[OFF[layer]:OFF[layer+1]]
                for k,target in zip([0,1,2,4,8,16,32],e.output):assert bool((target.abs()<=1).all()) and bool(((target-base).abs()<=1).all()) and int((target!=base).sum())<=k
                sync();start=time.perf_counter()
                for _ in range(30):e.propose(c,s,x,y,rng)
                sync();elapsed=(time.perf_counter()-start)/30
                records.append(dict(stage=stage,layer=layer,mode=name,gradient_relative_l2=rel,gradient_max_abs=maximum,seconds_per_proposal=elapsed))
            sync();start=time.perf_counter()
            for _ in range(30):serial.propose(c,s,x,y,rng)
            sync();records.append(dict(stage=stage,layer=layer,mode='serial16',seconds_per_proposal=(time.perf_counter()-start)/30))
        dump(ROOT/'preflight-progress.json',dict(completed_layer=layer,records=records));print('E43 preflight layer',layer,flush=True)
        del serial,basis,random
    dump(ROOT/'preflight.json',dict(passed=True,records=records,torch=torch.__version__,gpu=torch.cuda.get_device_name(),trained_source_sha256=sha(ckpath),source_hashes={p.name:sha(p) for p in paths},test_evaluations=0))
    print('E43 PREFLIGHT PASSED',flush=True)
if __name__=='__main__':main()
