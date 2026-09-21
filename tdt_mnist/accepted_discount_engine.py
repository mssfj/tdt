"""Discount first-moment evidence only on accepted changed coordinates."""
import torch
from moment_vector_engine import MomentVectorEngine

def discount_first(first,changed,retention):
    assert 0<=retention<=1
    first.mul_(torch.where(changed,retention,1.))

class AcceptedDiscountEngine(MomentVectorEngine):
    def __init__(self,*args,retention=1.,**kwargs):
        self.retention=retention;self.beta=.9
        super().__init__(*args,moment='rms',**kwargs)
    def accepted_update(self,changed):
        discount_first(self.first,changed,self.retention)
    def state_dict(self):
        d=super().state_dict();d['retention']=self.retention;return d
