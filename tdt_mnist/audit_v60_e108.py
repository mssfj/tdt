import json
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_forward
from audit_v60_e77 import audit as original_audit
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    original_audit(engines,select,guard,c,s,x,y,batch,full,out)
    result=json.loads((out/'audit.json').read_text());rows=[];rng=np.random.default_rng(1082000)
    for l,e in enumerate(engines):
        targets=e.propose(c,s,x[:batch],y[:batch],rng);ix=np.arange(OFF[l],OFF[l+1]);ts=targets if guard.p==7 else targets[[0,-1]]
        ids=np.arange(batch,2*batch);losses=guard.losses(c,s,ix,ts.cpu().numpy(),x,y,np.tile(ids,(guard.p,1)));errors=[]
        for z,loss in zip(ts,losses):
            cc=c.clone();cc[ix]=z
            ref=float(F.cross_entropy(model_forward(x[ids],matrices(cc,s),'relu'),y[ids]))
            errors.append(abs(ref-float(loss)))
        assert max(errors)<1e-6,(l,max(errors))
        e.reset_statistics();rows.append(dict(layer=l,candidates=guard.p,max_error=max(errors)))
    result['second_batch_candidates']=rows;dump(out/'audit.json',result)
