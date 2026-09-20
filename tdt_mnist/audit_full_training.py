import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import matrices,dump
from forward_coordinate_engine_v2 import model_forward
@torch.no_grad()
def audit_full(ev,c,s,indices,targets,x,y,out):
    measured=ev.full_losses(c,s,indices,targets,x,y);reference=[]
    for target in targets:
        cc=c.clone();cc[torch.as_tensor(indices,device='cuda')]=torch.as_tensor(target,device='cuda',dtype=cc.dtype);m=matrices(cc,s);total=0.
        for start in range(0,len(x),ev.batch):
            n=min(ev.batch,len(x)-start);ix=np.arange(start,start+n)
            if n<ev.batch:ix=np.pad(ix,(0,ev.batch-n),mode='edge')
            logits=model_forward(x[ix],m,'silu')
            total+=float(F.cross_entropy(logits[:n],y[ix][:n],reduction='sum'))
        reference.append(total/len(x))
    error=float(np.max(abs(measured-np.array(reference))));assert error<1e-6,error
    eager=ev.run().clone();ev.graph.replay();assert torch.equal(eager,ev.output)
    dump(out/'full-training-audit.json',dict(passed=True,n=len(x),batch=ev.batch,remainder=len(x)%ev.batch,max_ce_error=error,graph_eager_exact=True))
