"""Simultaneous residual-block candidates with a total 32-weight budget."""
import numpy as np
import torch
from experiment_v59 import OFF
from budget_moment_engine import budget_candidates
KS=(0,1,2,4,8,16,32)
GROUPS=[(0,)]+[(1+2*i,2+2*i) for i in range(7)]+[(15,)]
def combine(bases,scores,rule):
    if len(bases)==1 or rule=='pooled':return budget_candidates(torch.cat(bases),torch.cat(scores),KS)
    assert rule=='balanced' and len(bases)==2
    a=budget_candidates(bases[0],scores[0],KS);b=budget_candidates(bases[1],scores[1],KS)
    return torch.stack([torch.cat([a[KS.index((k+1)//2)],b[KS.index(k//2)]]) for k in KS])
def propose(engines,c,s,x,y,rng,group,rule):
    bases=[];scores=[];indices=[]
    for l in group:
        e=engines[l];e.propose(c,s,x,y,rng)
        scores.append((e.first/(1-.9**e.t))/((e.second/(1-.99**e.t)).sqrt()+1e-8))
        bases.append(c[OFF[l]:OFF[l+1]]);indices.append(np.arange(OFF[l],OFF[l+1]))
    return np.concatenate(indices),combine(bases,scores,rule)
