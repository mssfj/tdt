"""Randomized ranking within the best 256 legal RMS-sensitivity edges."""
import numpy as np
import torch
from experiment_v59 import OFF
from moment_vector_engine import MomentVectorEngine

def diverse_candidates(base,score,noise,strength):
    costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1)
    values,edge=costs.min(1);pool=torch.argsort(values,stable=True)[:256]
    v=values[pool];perturbed=v-strength*v.abs().mean()*noise
    perturbed=torch.where(v<0,perturbed,torch.inf)
    order=torch.argsort(perturbed,stable=True)[:32];ix=pool[order]
    delta=(2*edge[ix]-1)*(values[ix]<0)
    result=[]
    for k in [0,1,2,4,8,16,32]:
        z=base.clone();z[ix[:k]]=(z[ix[:k]].long()+delta[:k]).to(torch.int8);result.append(z)
    return torch.stack(result)

class DiverseMomentEngine(MomentVectorEngine):
    def __init__(self,*args,strength=0.,**kwargs):
        self.strength=strength
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        self.last_noise=rng.gumbel(size=256).astype(np.float32)
        noise=torch.from_numpy(self.last_noise).to(score.device)
        return diverse_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,noise,self.strength)
    def state_dict(self):
        d=super().state_dict();d['strength']=self.strength;return d
