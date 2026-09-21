import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,SHAPES,matrices,dump
from forward_coordinate_engine_v2 import model_trace,stable_suffix,model_forward
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    xx,yy=x[:batch],y[:batch];rng=np.random.default_rng(760000);expected=[];m=matrices(c,s)
    for e in engines:
        e.load(c,s,xx,yy,rng);a,g=e.run();expected.append((a.clone(),g.clone()))
    records=[]
    for layer in list(range(16))+list(reversed(range(16))):
        e=engines[layer];e.graph.replay();a,g=expected[layer]
        assert torch.equal(a,e.output) and torch.equal(g,e.gradient),(layer,'pool mismatch')
        base=c[OFF[layer]:OFF[layer+1]]
        for k,target in zip([0,1,2,4,8,16,32],e.output):assert bool((target.abs()<=1).all()) and bool(((target-base).abs()<=(2 if full else 1)).all()) and int((target!=base).sum())<=k
    for layer in range(16):
        e=engines[layer];e.graph.replay();t=model_trace(xx,m,'relu');z=t['outputs'][layer];base=c[OFF[layer]:OFF[layer+1]];ref=F.cross_entropy(stable_suffix(z,layer,t,m,'relu',c,s),yy);errors=[]
        for j in sorted(set([0,e.count//3,2*e.count//3,e.count-1])):
            ix=int(e.indices[j]);row,col=divmod(ix,SHAPES[layer][1]);cur=int(base[ix]);targets=[v for v in [-1,0,1] if v!=cur] if full else [max(-1,cur-1),min(1,cur+1)]
            for edge,v in enumerate(targets):
                if v==cur:continue
                z2=z.clone();z2[:,row]+=(v-cur)*s[layer]*t['inputs'][layer][:,col]
                delta=F.cross_entropy(stable_suffix(z2,layer,t,m,'relu',c,s),yy)-ref;errors.append(float(abs(delta-e.gradient[j,edge])))
        assert max(errors)<1e-6,(layer,max(errors));records.append(dict(layer=layer,max_error=max(errors)))
    ref=float(F.cross_entropy(model_forward(xx,m,'relu'),yy))
    for ev in [select,guard]:
        losses=ev.losses(c,s,None,None,x,y,np.tile(np.arange(batch),(ev.p,1)));assert np.max(abs(losses-ref))<1e-6
    dump(out/'audit.json',dict(passed=True,batch=batch,full_state=full,pool_forward_reverse_exact=True,records=records))
