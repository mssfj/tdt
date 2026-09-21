import json,gc
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_forward
from activation_evaluator import ActivationEvaluator
from audit_v60_e77 import audit as original_audit
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out,sb,gb):
    a=ActivationEvaluator(7,batch,activation='relu');b=ActivationEvaluator(2,batch,activation='relu')
    original_audit(engines,a,b,c,s,x,y,batch,full,out)
    del a,b;gc.collect()
    result=json.loads((out/'audit.json').read_text());rows=[];rng=np.random.default_rng(1112000)
    for l,e in enumerate(engines):
        targets=e.propose(c,s,x[:batch],y[:batch],rng);ix=np.arange(OFF[l],OFF[l+1]);errors=[]
        for ev,n,start in [(select,sb,512),(guard,gb,2560)]:
            ts=targets if ev.p==7 else targets[[0,-1]];ids=np.arange(start,start+n)
            losses=ev.losses(c,s,ix,ts.cpu().numpy(),x,y,np.tile(ids,(ev.p,1)))
            for z,loss in zip(ts,losses):
                cc=c.clone();cc[ix]=z
                ref=float(F.cross_entropy(model_forward(x[ids],matrices(cc,s),'relu'),y[ids]))
                errors.append(abs(ref-float(loss)))
        assert max(errors)<1e-6,(l,max(errors))
        e.reset_statistics();rows.append(dict(layer=l,selection_batch=sb,guard_batch=gb,max_error=max(errors)))
    result['evaluation_batches']=rows;dump(out/'audit.json',result)
