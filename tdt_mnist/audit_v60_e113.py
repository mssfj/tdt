import json
import numpy as np
import torch
from experiment_v59 import OFF,dump
from audit_v60_e77 import audit as original_audit
from audit_agreement_cpu import oracle
from agreement_moment_engine import AgreementMomentEngine
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    original_audit(engines,select,guard,c,s,x,y,batch,full,out)
    result=json.loads((out/'audit.json').read_text());records=[];rng=np.random.default_rng(1133000)
    for l,e in enumerate(engines):
        if not isinstance(e,AgreementMomentEngine):continue
        blocked=0
        for j in range(3):
            ids=np.arange(j*batch,(j+1)*batch);z=e.propose(c,s,x[ids],y[ids],rng)
            score=(e.first/(1-.9**e.t))/((e.second/(1-.99**e.t)).sqrt()+1e-8)
            base=c[OFF[l]:OFF[l+1]];ref=oracle(base.cpu().numpy(),score.cpu().numpy(),e.gradient.cpu().numpy())
            assert np.array_equal(z.cpu().numpy(),ref),(l,j)
            blocked+=int((score*e.gradient<=0).sum())
        e.reset_statistics();records.append(dict(layer=l,steps=3,nonagreeing_coordinates=blocked))
    result['agreement_oracle']=records;dump(out/'audit.json',result)
