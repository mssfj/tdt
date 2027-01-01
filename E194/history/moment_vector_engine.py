"""Forward finite-difference moments rank discrete updates; no latent weights."""
import torch
from experiment_v59 import OFF
from forward_coordinate_engine_v2 import VectorEngine,KS
class MomentVectorEngine(VectorEngine):
    def __init__(self,*args,moment='raw',**kwargs):
        super().__init__(*args,mode='basis',**kwargs)
        self.moment=moment
        n=OFF[self.layer+1]-OFF[self.layer]
        self.first=torch.zeros(n,device='cuda');self.second=torch.zeros(n,device='cuda');self.t=0
    def reset_statistics(self):
        self.first.zero_();self.second.zero_();self.t=0
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        g=self.gradient
        if self.moment=='raw':return self.output
        self.t+=1;self.first.mul_(.9).add_(g,alpha=.1)
        score=self.first/(1-.9**self.t)
        if self.moment=='rms':
            self.second.mul_(.99).addcmul_(g,g,value=.01)
            score=score/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        base=c[OFF[self.layer]:OFF[self.layer+1]]
        costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1)
        values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32]
        delta=(2*edge[ix]-1)*(values[ix]<0)
        result=[]
        for k in KS:
            z=base.clone();z[ix[:k]]=(z[ix[:k]].long()+delta[:k]).to(torch.int8);result.append(z)
        return torch.stack(result)
    def state_dict(self):
        return dict(moment=self.moment,first=self.first.cpu(),second=self.second.cpu(),t=self.t)
