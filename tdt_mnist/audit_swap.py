import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,SHAPES,matrices,dump
from forward_coordinate_engine_v2 import model_forward
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    xx,yy=x[:batch],y[:batch];rng=np.random.default_rng(791000);expected=[];records=[];ref=F.cross_entropy(model_forward(xx,matrices(c,s),'silu'),yy)
    for e in engines:
        e.load(c,s,xx,yy,rng);a,g=e.run();expected.append((a.clone(),g.clone()))
        pairs=e.pair_indices;assert len(torch.unique(pairs))==128 and bool((pairs[:,0]//SHAPES[e.layer][1]==pairs[:,1]//SHAPES[e.layer][1]).all())
    for l in list(range(16))+list(reversed(range(16))):
        e=engines[l];e.graph.replay();a,g=expected[l];assert torch.equal(a,e.output) and torch.equal(g,e.gradient)
        base=c[OFF[l]:OFF[l+1]].view(SHAPES[l]);sorted_base=base.sort(1).values
        for k,t in zip([0,1,2,4,8,16,32],e.output):assert bool((t.abs()<=1).all()) and int((t!=base.flatten()).sum())<=2*k and torch.equal(t.view_as(base).sort(1).values,sorted_base)
    for l,e in enumerate(engines):
        e.graph.replay();errors=[]
        for j in [0,21,42,63]:
            ix=e.pair_indices[j]+OFF[l];cc=c.clone();cc[ix]=c[ix].flip(0);actual=F.cross_entropy(model_forward(xx,matrices(cc,s),'silu'),yy)-ref;errors.append(float(abs(actual-e.gradient[j])))
        assert max(errors)<1e-6,(l,max(errors));records.append(dict(layer=l,max_error=max(errors)))
    dump(out/'audit.json',dict(passed=True,records=records,preserved_each_row_code_counts=True))
