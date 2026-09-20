"""Fractional second-moment normalization for discrete forward-only proposals."""
import torch
from experiment_v59 import OFF
from forward_coordinate_engine_v2 import KS
from moment_vector_engine import MomentVectorEngine

def fractional_candidates(base,first,second,t,power):
    assert t>0 and 0<power<=.5
    score=(first/(1-.9**t))/((second/(1-.99**t)).pow(power)+1e-8)
    costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1)
    values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32]
    delta=(2*edge[ix]-1)*(values[ix]<0)
    result=[]
    for k in KS:
        z=base.clone();z[ix[:k]]=(z[ix[:k]].long()+delta[:k]).to(torch.int8);result.append(z)
    return torch.stack(result)

class FractionalMomentEngine(MomentVectorEngine):
    def __init__(self,*args,power=.25,**kwargs):
        assert 0<power<=.5
        self.power=power
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        return fractional_candidates(c[OFF[self.layer]:OFF[self.layer+1]],self.first,self.second,self.t,self.power)
    def state_dict(self):
        d=super().state_dict();d['power']=self.power;return d
