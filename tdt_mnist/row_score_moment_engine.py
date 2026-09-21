"""Normalize RMS proposal scores per output neuron, leaving inference fixed."""
import torch
from experiment_v59 import OFF,SHAPES
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates
from forward_coordinate_engine_v2 import KS

def normalize_rows(score,shape,power):
    if power==0:return score
    q=score.reshape(shape)
    scale=q.square().mean(1,keepdim=True).sqrt().clamp_min(1e-8)
    return (q/scale.pow(power)).flatten()

class RowScoreMomentEngine(MomentVectorEngine):
    def __init__(self,*args,power=0,**kwargs):
        self.power=power;self.beta=.9
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        self.adjusted_score=normalize_rows(score,SHAPES[self.layer],self.power)
        return budget_candidates(c[OFF[self.layer]:OFF[self.layer+1]],self.adjusted_score,KS)
    def state_dict(self):
        d=super().state_dict();d['power']=self.power;return d
