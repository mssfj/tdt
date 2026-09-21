"""Configurable temporal averaging of forward sensitivities."""
import torch
from experiment_v59 import OFF
from forward_coordinate_engine_v2 import VectorEngine
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates

def accumulate(first,second,g,beta,beta2):
    assert 0<=beta<1 and 0<=beta2<1
    first.mul_(beta).add_(g,alpha=1-beta)
    second.mul_(beta2).addcmul_(g,g,value=1-beta2)

class SecondTemporalMomentEngine(MomentVectorEngine):
    def __init__(self,*args,beta=.9,beta2=.99,**kwargs):
        self.beta=beta;self.beta2=beta2
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        VectorEngine.propose(self,c,s,x,y,rng)
        self.t+=1;accumulate(self.first,self.second,self.gradient,self.beta,self.beta2)
        score=(self.first/(1-self.beta**self.t))/((self.second/(1-self.beta2**self.t)).sqrt()+1e-8)
        return budget_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,(0,1,2,4,8,16,32))
    def state_dict(self):
        d=super().state_dict();d['beta']=self.beta;d['beta2']=self.beta2;return d
