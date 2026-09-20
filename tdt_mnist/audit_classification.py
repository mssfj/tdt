import numpy as np
import torch
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_forward
from classification_objective_v60 import ClassificationEvaluator,losses
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    weight=engines[0].error_weight;xx,yy=x[:batch],y[:batch];rng=np.random.default_rng(780000);expected=[];records=[]
    ref=losses(model_forward(xx,matrices(c,s),'silu'),yy,weight).mean()
    for e in engines:
        e.load(c,s,xx,yy,rng);a,g=e.run();expected.append((a.clone(),g.clone()))
    for l in list(range(16))+list(reversed(range(16))):
        e=engines[l];e.graph.replay();a,g=expected[l];assert torch.equal(a,e.output) and torch.equal(g,e.gradient)
        base=c[OFF[l]:OFF[l+1]]
        for k,t in zip([0,1,2,4,8,16,32],e.output):assert bool((t.abs()<=1).all()) and int((t!=base).sum())<=k
    for l,e in enumerate(engines):
        e.graph.replay();errors=[]
        for j in [0,21,42,63]:
            ix=int(e.indices[j])+OFF[l];cur=int(c[ix])
            for edge,value in enumerate([v for v in [-1,0,1] if v!=cur]):
                cc=c.clone();cc[ix]=value;actual=losses(model_forward(xx,matrices(cc,s),'silu'),yy,weight).mean()-ref;errors.append(float(abs(actual-e.gradient[j,edge])))
        assert max(errors)<1e-6,(l,max(errors));records.append(dict(layer=l,max_batch_error=max(errors)))
    for ev in [select,guard]:
        measured=ev.losses(c,s,None,None,x,y,np.tile(np.arange(batch),(ev.p,1)));assert np.max(abs(measured-float(ref)))<1e-6
    ev=ClassificationEvaluator(9,batch,error_weight=weight);full_records=[]
    for l in [0,7,15]:
        e=engines[l];e.propose(c,s,x,y,np.random.default_rng(781000+l));base=c[OFF[l]:OFF[l+1]].cpu().numpy();targets=[base.copy()];js=[0,21,42,63]
        for j in js:
            ix=e.last_full_indices[j];cur=base[ix]
            for value in [v for v in [-1,0,1] if v!=cur]:
                t=base.copy();t[ix]=value;targets.append(t)
        measured=ev.full_losses(c,s,np.arange(OFF[l],OFF[l+1]),np.array(targets),x,y);err=float(np.max(abs((measured[1:]-measured[0]).reshape(4,2)-e.last_full_differences[js])));assert err<1e-6,(l,err);full_records.append(dict(layer=l,max_full_error=err))
    dump(out/'audit.json',dict(passed=True,error_weight=weight,records=records,full_records=full_records))
