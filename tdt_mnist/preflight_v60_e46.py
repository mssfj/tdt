"""Audit direct suffix edge proposals before learning."""
import gc,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,matrices,dump
from experiment_v60_e40 import sha
from forward_coordinate_engine_v2 import model_trace,stable_suffix
from suffix_direct_engine import DirectEngine
BASE=HERE/'results/e46-v60-20260920'
@torch.no_grad()
def audit(act):
    ROOT=BASE/'audits'/act
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'sources').mkdir(exist_ok=True)
    
    paths=[Path(__file__),HERE/'E46_ACTIVATION_PROTOCOL.md',HERE/'suffix_direct_engine.py',HERE/'forward_coordinate_engine_v2.py',HERE/'activation_evaluator.py',HERE/'train_v60_e46.py']
    for p in paths:
        q=ROOT/'sources'/p.name
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();data=datasets();x,y=data[0][0][:128],data[0][1][:128];rng=np.random.default_rng(750000)
    ckpath=HERE/f'results/e44-v60-20260920/screen/{act}/best.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    states=[('initial',*initial(0)),('trained',ck['codes'],ck['scales'])];records=[]
    for count in [64]:
        for layer in range(16):
            e=DirectEngine(layer,count=count,activation=act)
            for stage,c,s in states:
                c,s=c.cuda(),s.cuda();e.load(c,s,x,y,rng);a,g=e.run();a,g=a.clone(),g.clone();e.graph.replay()
                assert torch.equal(a,e.output) and torch.equal(g,e.gradient)
                m=matrices(c,s);t=model_trace(x,m,act);z=t['outputs'][layer];base=c[OFF[layer]:OFF[layer+1]]
                loss0=F.cross_entropy(stable_suffix(z,layer,t,m,act,c,s),y)
                errors=[]
                for j in np.unique(np.linspace(0,count-1,8,dtype=int)):
                    ix=int(e.indices[j]);row,col=divmod(ix,SHAPES[layer][1]);cur=int(base[ix])
                    for edge,delta in enumerate([-1,1]):
                        if not -1<=cur+delta<=1:assert torch.isinf(e.gradient[j,edge]);continue
                        out=z.clone();out[:,row]+=delta*s[layer]*t['inputs'][layer][:,col]
                        loss=F.cross_entropy(stable_suffix(out,layer,t,m,act,c,s),y)-loss0
                        errors.append(float(abs(loss-e.gradient[j,edge])))
                maximum=max(errors);assert maximum<1e-6,(stage,layer,count,maximum)
                for k,target in zip([0,1,2,4,8,16,32],e.output):assert bool((target.abs()<=1).all()) and bool(((target-base).abs()<=1).all()) and int((target!=base).sum())<=k
                records.append(dict(stage=stage,layer=layer,count=count,max_loss_error=maximum))
            del e;gc.collect();torch.cuda.empty_cache()
        print('E46 audit',act,count,'passed',flush=True)
    dump(ROOT/'preflight.json',dict(passed=True,records=records,source_hashes={p.name:sha(p) for p in paths},test_evaluations=0))
if __name__=='__main__':
    for act in ['relu','leaky01','leaky05','silu']:audit(act)
