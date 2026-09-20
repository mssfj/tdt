import numpy as np
import torch
from experiment_v59 import OFF,dump
from audit_exact_suffix import audit as audit_batch
from full_training_evaluator import FullTrainingEvaluator
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    audit_batch(engines,select,guard,c,s,x,y,batch,full,out)
    ev=FullTrainingEvaluator(9,batch);records=[]
    for l in [0,7,15]:
        e=engines[l];e.propose(c,s,x,y,np.random.default_rng(781000+l));base=c[OFF[l]:OFF[l+1]].cpu().numpy();targets=[base.copy()];js=[0,21,42,63]
        for j in js:
            ix=e.last_full_indices[j];cur=base[ix]
            for value in [v for v in [-1,0,1] if v!=cur]:
                target=base.copy();target[ix]=value;targets.append(target)
        losses=ev.full_losses(c,s,np.arange(OFF[l],OFF[l+1]),np.array(targets),x,y);diff=(losses[1:]-losses[0]).reshape(4,2);err=float(np.max(abs(diff-e.last_full_differences[js])));assert err<1e-6,(l,err);records.append(dict(layer=l,max_ce_difference_error=err))
    dump(out/'full-exact-audit.json',dict(passed=True,n=len(x),records=records))
