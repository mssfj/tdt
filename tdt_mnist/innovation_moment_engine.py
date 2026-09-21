"""Sensitivity innovation normalization; no latent model weights."""
import torch
from experiment_v59 import OFF
from forward_coordinate_engine_v2 import VectorEngine
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates

def accumulate(first,second,g,mode):
    assert mode in ['rms','innovation']
    first.mul_(.9).add_(g,alpha=.1)
    residual=g if mode=='rms' else g-first
    second.mul_(.99).addcmul_(residual,residual,value=.01)

class InnovationMomentEngine(MomentVectorEngine):
    def __init__(self,*args,second_mode='innovation',**kwargs):
        assert second_mode in ['rms','innovation']
        self.second_mode=second_mode
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        VectorEngine.propose(self,c,s,x,y,rng)
        self.t+=1;accumulate(self.first,self.second,self.gradient,self.second_mode)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        return budget_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,(0,1,2,4,8,16,32))
    def state_dict(self):
        d=super().state_dict();d['second_mode']=self.second_mode;return d
