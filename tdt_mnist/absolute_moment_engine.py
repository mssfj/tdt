"""Mean-absolute sensitivity normalization for discrete proposal ranking."""
import torch
from experiment_v59 import OFF
from forward_coordinate_engine_v2 import VectorEngine
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates

def accumulate(first,second,g,kind):
    first.mul_(.9).add_(g,alpha=.1)
    if kind=='rms':second.mul_(.99).addcmul_(g,g,value=.01)
    elif kind=='absolute':second.mul_(.99).add_(g.abs(),alpha=.01)
    else:raise ValueError(kind)
def score(first,second,t,kind):
    v=second/(1-.99**t)
    if kind=='rms':v=v.sqrt()
    return (first/(1-.9**t))/(v+1e-8)
class AbsoluteMomentEngine(MomentVectorEngine):
    def __init__(self,*args,kind='rms',**kwargs):
        self.kind=kind;self.beta=.9
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        VectorEngine.propose(self,c,s,x,y,rng)
        self.t+=1;accumulate(self.first,self.second,self.gradient,self.kind)
        return budget_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score(self.first,self.second,self.t,self.kind),(0,1,2,4,8,16,32))
    def state_dict(self):
        d=super().state_dict();d['normalization_kind']=self.kind;return d
