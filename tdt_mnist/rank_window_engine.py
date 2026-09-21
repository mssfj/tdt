"""Rank candidates in a fixed lower window of legal discrete changes."""
import torch
from experiment_v59 import OFF
from moment_vector_engine import MomentVectorEngine

def window_candidates(base,score,skip):
    assert isinstance(skip,int) and skip>=0
    costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1)
    values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[skip:skip+32]
    delta=(2*edge[ix]-1)*(values[ix]<0);rows=[]
    for k in (0,1,2,4,8,16,32):
        z=base.clone();z[ix[:k]]=(z[ix[:k]].long()+delta[:k]).to(torch.int8);rows.append(z)
    return torch.stack(rows)

class RankWindowEngine(MomentVectorEngine):
    def __init__(self,*args,skip=16,**kwargs):
        self.skip=skip;super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        return window_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,self.skip)
    def state_dict(self):
        d=super().state_dict();d['skip']=self.skip;return d
