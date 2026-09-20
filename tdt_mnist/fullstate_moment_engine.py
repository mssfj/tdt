"""Moment-ranked full ternary replacement; statistics never serve as weights."""
import torch
from experiment_v59 import OFF
from forward_coordinate_engine_v2 import KS
from moment_vector_engine import MomentVectorEngine

def fullstate_candidates(base,score):
    states=torch.tensor([-1,0,1],device=base.device,dtype=torch.int8)
    delta=states.long()[None,:]-base.long()[:,None]
    costs=delta*score[:,None]
    values,choice=costs.min(1)
    ix=torch.argsort(values,stable=True)[:32]
    targets=states[choice[ix]]
    targets=torch.where(values[ix]<0,targets,base[ix])
    result=[]
    for k in KS:
        z=base.clone();z[ix[:k]]=targets[:k];result.append(z)
    return torch.stack(result)

class FullstateMomentEngine(MomentVectorEngine):
    fullstate=True
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        score=self.first/(1-.9**self.t)
        if self.moment=='rms':score=score/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        assert self.moment in ['rms','momentum']
        return fullstate_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score)
