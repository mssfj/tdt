import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_forward
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    xx,yy=x[:batch],y[:batch];rng=np.random.default_rng(780000);expected=[];records=[]
    ref=F.cross_entropy(model_forward(xx,matrices(c,s),'silu'),yy)
    for e in engines:
        e.load(c,s,xx,yy,rng);a,g=e.run();expected.append((a.clone(),g.clone()))
    for layer in list(range(16))+list(reversed(range(16))):
        e=engines[layer];e.graph.replay();a,g=expected[layer];assert torch.equal(a,e.output) and torch.equal(g,e.gradient)
        base=c[OFF[layer]:OFF[layer+1]]
        for k,target in zip([0,1,2,4,8,16,32],e.output):assert bool((target.abs()<=1).all()) and int((target!=base).sum())<=k
    for l,e in enumerate(engines):
        e.graph.replay();errors=[]
        for j in [0,21,42,63]:
            ix=int(e.indices[j])+OFF[l];cur=int(c[ix]);targets=[v for v in [-1,0,1] if v!=cur]
            for edge,v in enumerate(targets):
                cc=c.clone();cc[ix]=v;actual=F.cross_entropy(model_forward(xx,matrices(cc,s),'silu'),yy)-ref
                errors.append(float(abs(actual-e.gradient[j,edge])))
        assert max(errors)<1e-6,(l,max(errors));records.append(dict(layer=l,max_ce_difference_error=max(errors)))
    for ev in [select,guard]:
        losses=ev.losses(c,s,None,None,x,y,np.tile(np.arange(batch),(ev.p,1)));assert np.max(abs(losses-float(ref)))<1e-6
    dump(out/'audit.json',dict(passed=True,records=records,pool_forward_reverse_exact=True,ordinary_full_forward_reference=True))
