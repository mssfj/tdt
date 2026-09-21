"""Average complete forward finite differences at multiple perturbation widths."""
import torch
from experiment_v59 import OFF
from forward_coordinate_engine_v2 import VectorEngine,KS
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates
class MultiRadiusMomentEngine(MomentVectorEngine):
    def __init__(self,*args,factors=(1.,),**kwargs):
        self.factors=tuple(factors);self.beta=.9
        assert self.factors and all(f>0 for f in self.factors)
        super().__init__(*args,moment='rms',**kwargs)
    def run(self):
        if self.factors==(1.,):return VectorEngine.run(self)
        original=self.radius;gradients=[]
        try:
            for factor in self.factors:
                self.radius=original*factor
                _,g=VectorEngine.run(self);gradients.append(g)
        finally:self.radius=original
        g=torch.stack(gradients).mean(0)
        return budget_candidates(self.codes[OFF[self.layer]:OFF[self.layer+1]],g,KS),g
    def state_dict(self):
        d=super().state_dict();d['radius_factors']=self.factors;return d
