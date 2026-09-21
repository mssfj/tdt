"""Variable nested discrete update budget with the same RMS sensitivity score."""
import torch
from experiment_v59 import OFF
from moment_vector_engine import MomentVectorEngine

def budget_candidates(base,score,ks):
    assert ks[0]==0 and list(ks)==sorted(set(ks)) and ks[-1]<=len(base)
    costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1)
    values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:ks[-1]]
    delta=(2*edge[ix]-1)*(values[ix]<0)
    result=[]
    for k in ks:
        z=base.clone();z[ix[:k]]=(z[ix[:k]].long()+delta[:k]).to(torch.int8);result.append(z)
    return torch.stack(result)

class BudgetMomentEngine(MomentVectorEngine):
    def __init__(self,*args,ks=(0,1,2,4,8,16,32),**kwargs):
        self.ks=tuple(ks)
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        return budget_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,self.ks)
    def state_dict(self):
        d=super().state_dict();d['ks']=self.ks;return d
