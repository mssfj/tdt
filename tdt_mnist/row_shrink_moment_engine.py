"""Shrink per-weight second moments toward output-row averages for proposals only."""
import torch
from experiment_v59 import OFF,SHAPES
from forward_coordinate_engine_v2 import VectorEngine
from moment_vector_engine import MomentVectorEngine
from second_temporal_moment_engine import accumulate
from budget_moment_engine import budget_candidates

def normalized_score(first,second,t,shape,alpha):
    assert 0<=alpha<=1 and t>0
    v=(second/(1-.99**t)).reshape(shape)
    mixed=(1-alpha)*v+alpha*v.mean(dim=1,keepdim=True)
    return ((first/(1-.9**t)).reshape(shape)/(mixed.sqrt()+1e-8)).flatten()

class RowShrinkMomentEngine(MomentVectorEngine):
    def __init__(self,*args,alpha=0.,**kwargs):
        self.alpha=alpha;self.beta=.9;self.beta2=.99
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        VectorEngine.propose(self,c,s,x,y,rng)
        self.t+=1;accumulate(self.first,self.second,self.gradient,.9,.99)
        score=normalized_score(self.first,self.second,self.t,SHAPES[self.layer],self.alpha)
        return budget_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,(0,1,2,4,8,16,32))
    def state_dict(self):
        d=super().state_dict();d['alpha']=self.alpha;return d
