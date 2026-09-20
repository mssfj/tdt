"""Screen 32 coordinates by forward finite differences, retain 32 random coordinates."""
import torch
from experiment_v59 import OFF,SHAPES
from forward_coordinate_engine_v2 import VectorEngine
from suffix_direct_engine_v4 import DirectEngine
class HierarchicalEngine(DirectEngine):
    def __init__(self,layer,batch=128,count=64,activation='silu',full_state=True,pool=None):
        assert count==64
        self.basis=torch.eye(SHAPES[layer][0],device='cuda')[:,None,:];self.radius=.05;self.mode='basis'
        self.random_indices=torch.arange(count,device='cuda')
        super().__init__(layer,batch=batch,count=count,activation=activation,full_state=full_state,pool=pool)
    def run(self):
        _,g=VectorEngine.run(self);base=self.codes[OFF[self.layer]:OFF[self.layer+1]].float()
        if self.full_state:
            values=torch.stack([torch.where(base==-1,0.,-1.),torch.where(base==1,0.,1.)],1)
        else:values=torch.stack([(base-1).clamp_min(-1),(base+1).clamp_max(1)],1)
        delta=values-base[:,None];predicted=torch.where(delta!=0,delta*g[:,None],torch.inf).min(1).values
        screened=torch.argsort(predicted,stable=True)[:32]
        overlap=(self.random_indices[:,None]==screened[None,:]).any(1)
        ranks=torch.arange(64,device='cuda')+overlap.long()*64
        random=self.random_indices[torch.argsort(ranks,stable=True)[:32]]
        self.indices.copy_(torch.cat([screened,random]))
        return super().run()
    def load(self,c,s,x,y,rng):
        super().load(c,s,x,y,rng);self.random_indices.copy_(self.indices)
