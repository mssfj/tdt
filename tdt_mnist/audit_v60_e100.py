import json
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_forward
from audit_v60_e77 import audit as original_audit
from layer_group_proposals import GROUPS,propose,KS
from audit_layer_group_cpu import oracle
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,rule,out):
    original_audit(engines,select,guard,c,s,x,y,batch,False,out)
    result=json.loads((out/'audit.json').read_text());rows=[];rng=np.random.default_rng(1002000)
    groups=[(l,) for l in range(16)] if rule=='single' else GROUPS
    for group in groups:
        ix,targets=propose(engines,c,s,x[:batch],y[:batch],rng,group,'pooled' if rule=='single' else rule)
        bs=[c[OFF[l]:OFF[l+1]].cpu().numpy() for l in group];gs=[]
        for l in group:
            e=engines[l];gs.append(((e.first/(1-.9**e.t))/((e.second/(1-.99**e.t)).sqrt()+1e-8)).cpu().numpy())
        assert np.array_equal(targets.cpu().numpy(),oracle(bs,gs,'pooled' if rule=='single' else rule))
        losses=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(np.arange(batch),(7,1)));errors=[]
        for k,z,loss in zip(KS,targets,losses):
            cc=c.clone();cc[ix]=z
            ref=float(F.cross_entropy(model_forward(x[:batch],matrices(cc,s),'relu'),y[:batch]))
            errors.append(abs(ref-float(loss)))
            assert int((cc!=c).sum())<=k and bool(((cc-c).abs()<=1).all())
        assert max(errors)<1e-6,(group,max(errors))
        gl=guard.losses(c,s,ix,torch.stack([c[ix],targets[-1]]).cpu().numpy(),x,y,np.tile(np.arange(batch),(2,1)))
        assert np.max(np.abs(gl-losses[[0,-1]]))<1e-6
        rows.append(dict(group=group,max_forward_error=max(errors),candidate_oracle=True))
    for e in engines:e.reset_statistics()
    result['joint_candidates']=rows;dump(out/'audit.json',result)
