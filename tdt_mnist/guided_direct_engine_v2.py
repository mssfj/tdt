"""RMS sensitivity shortlist followed by individual direct-edge suffix scoring."""
import torch
from experiment_v59 import OFF
from moment_vector_engine import MomentVectorEngine
from suffix_direct_engine_v4 import DirectEngine

def shortlist(base,score,count):
    cost=torch.minimum(torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf))
    return torch.argsort(cost,stable=True)[:count]

class GuidedDirectEngine:
    def __init__(self,layer,count=64,pool=None,direct_pool=None,activation='relu',batch=128,radius=.05):
        self.layer=layer;self.count=count
        self.sensitivity=MomentVectorEngine(layer,batch=batch,radius=radius,activation=activation,pool=pool,moment='rms')
        self.direct=DirectEngine(layer,batch=batch,count=count,activation=activation,pool=direct_pool)
    def propose(self,c,s,x,y,rng):
        e=self.sensitivity;e.propose(c,s,x,y,rng)
        score=(e.first/(1-.9**e.t))/((e.second/(1-.99**e.t)).sqrt()+1e-8)
        idx=shortlist(c[OFF[self.layer]:OFF[self.layer+1]],score,self.count)
        d=self.direct
        d.codes.copy_(c);d.scales.copy_(s);d.x.copy_(x);d.y.copy_(y);d.indices.copy_(idx)
        d.graph.replay()
        return d.output
    def state_dict(self):
        return dict(count=self.count,sensitivity=self.sensitivity.state_dict())
