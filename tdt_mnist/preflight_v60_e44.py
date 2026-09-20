"""Audit activation-specific graph, scalar surrogate and original ReLU equivalence."""
import gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,initial,setup,datasets,matrices,dump,forward
from experiment_v60 import sync
from experiment_v60_e40 import sha
from forward_coordinate_engine_v2 import VectorEngine,stable_suffix,model_trace,model_forward
from activation_evaluator import ActivationEvaluator
ROOT=HERE/'results/e44-v60-20260920'
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'sources').mkdir(exist_ok=True)
    paths=[Path(__file__),HERE/'train_v60_e44.py',HERE/'activation_evaluator.py',HERE/'forward_coordinate_engine_v2.py',HERE/'E44_ACTIVATION_PROTOCOL.md',HERE/'experiment_v59.py',HERE/'activation_quantization.py',HERE/'experiment_v60_e40.py']
    for p in paths:
        q=ROOT/'sources'/p.name
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();data=datasets();x,y=data[0][0][:128],data[0][1][:128];rng=np.random.default_rng(747000)
    ckpath=HERE/'results/e43r2-v60-20260920/screen/basis/best.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    states=[('initial',*initial(0)),('trained',ck['codes'],ck['scales'])];records=[]
    for kind in ['relu','leaky01','leaky05','silu']:
        ev=ActivationEvaluator(2,128,activation=kind)
        for stage,c,s in states:
            c,s=c.cuda(),s.cuda();m=matrices(c,s)
            expected=F.cross_entropy(model_forward(x,m,kind),y)
            losses=ev.losses(c,s,None,None,x,y,np.tile(np.arange(128),(2,1)))
            assert np.max(np.abs(losses-float(expected)))<1e-6
            if kind=='relu':assert torch.equal(model_forward(x,m,kind),forward(x,m,.5))
        del ev
        for layer in range(16):
            e=VectorEngine(layer,mode='basis',activation=kind)
            for stage,c,s in states:
                c,s=c.cuda(),s.cuda();m=matrices(c,s);t=model_trace(x,m,kind);z=t['outputs'][layer];eps=.05*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
                e.load(c,s,x,y,rng);expected,eg=e.run();expected,eg=expected.clone(),eg.clone();e.graph.replay();sync()
                assert torch.equal(expected,e.output) and torch.equal(eg,e.gradient)
                estimate=torch.zeros_like(z)
                for j,v in enumerate(e.basis):
                    lp=F.cross_entropy(stable_suffix(z+eps*v,layer,t,m,kind,c,s),y,reduction='none');lm=F.cross_entropy(stable_suffix(z-eps*v,layer,t,m,kind,c,s),y,reduction='none')
                    estimate[:,j]=(lp-lm)/(2*eps[:,0])
                g=(estimate.T@t['inputs'][layer]/128*s[layer]).flatten();rel=float((e.gradient-g).norm()/g.norm().clamp_min(1e-12))
                assert rel<=.01,(kind,stage,layer,rel)
                base=c[OFF[layer]:OFF[layer+1]]
                for k,target in zip([0,1,2,4,8,16,32],e.output):assert bool((target.abs()<=1).all()) and bool(((target-base).abs()<=1).all()) and int((target!=base).sum())<=k
                records.append(dict(activation=kind,stage=stage,layer=layer,gradient_relative_l2=rel))
            del e;gc.collect();torch.cuda.empty_cache()
        dump(ROOT/'preflight-progress.json',dict(completed_activation=kind,records=records));print('E44 audit',kind,'passed',flush=True)
    dump(ROOT/'preflight.json',dict(passed=True,records=records,source_hashes={p.name:sha(p) for p in paths},trained_source_sha256=sha(ckpath),test_evaluations=0))
if __name__=='__main__':main()
