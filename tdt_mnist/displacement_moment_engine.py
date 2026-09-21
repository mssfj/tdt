"""Rank moment-normalized edges by their input-driven output displacement."""
import torch
from experiment_v59 import OFF,SHAPES,matrices
from forward_coordinate_engine_v2 import model_trace
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates

def displacement_score(score,inputs,power):
    q=inputs.square().mean(0);mu=q.mean().clamp_min(1e-12)
    metric=q/mu+.1
    return score/metric.pow(power)[None,:],metric
class DisplacementMomentEngine(MomentVectorEngine):
    def __init__(self,*args,power=0.,**kwargs):
        self.power=power;self.beta=.9
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        original=super().propose(c,s,x,y,rng)
        if self.power==0:return original
        inputs=model_trace(x,matrices(c,s),self.activation)['inputs'][self.layer]
        score=((self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)).reshape(SHAPES[self.layer])
        adjusted,self.metric=displacement_score(score,inputs,self.power)
        self.adjusted_score=adjusted.flatten()
        return budget_candidates(c[OFF[self.layer]:OFF[self.layer+1]],self.adjusted_score,(0,1,2,4,8,16,32))
    def state_dict(self):
        d=super().state_dict();d['displacement_power']=self.power;return d
