"""Keep only moment directions that also descend the current sensitivity."""
import torch
from experiment_v59 import OFF
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates

def agreement_candidates(base,score,current):
    filtered=torch.where(score*current>0,score,torch.zeros_like(score))
    return budget_candidates(base,filtered,(0,1,2,4,8,16,32))

class AgreementMomentEngine(MomentVectorEngine):
    def __init__(self,*args,**kwargs):super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        return agreement_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,self.gradient)
