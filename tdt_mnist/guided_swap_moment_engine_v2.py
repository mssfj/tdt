"""One sensitivity-guided disjoint ternary swap per output row."""
import torch
from experiment_v59 import OFF,SHAPES
from moment_vector_engine import MomentVectorEngine

def swap_candidates(base,score,shape,full):
    b=base.reshape(shape);g=score.to(torch.float64).reshape(shape);rows=torch.arange(shape[0],device=b.device)
    costs=[];left=[];right=[]
    for a,z in [(-1,0),(0,1)]+([(-1,1)] if full else []):
        lo,ix=torch.where(b==a,g,torch.inf).min(1)
        hi,jx=torch.where(b==z,g,-torch.inf).max(1)
        costs.append((lo-hi)*(z-a));left.append(ix);right.append(jx)
    costs=torch.stack(costs,1);values,pair=costs.min(1)
    ii=torch.stack(left,1)[rows,pair];jj=torch.stack(right,1)[rows,pair]
    order=torch.argsort(values,stable=True)[:16];result=[]
    for k in [0,1,2,4,8,16,32]:
        rr=order[:k//2];i=ii[rr];j=jj[rr];ok=values[rr]<0
        out=b.clone();out[rr,i]=torch.where(ok,b[rr,j],b[rr,i]);out[rr,j]=torch.where(ok,b[rr,i],b[rr,j]);result.append(out.flatten())
    return torch.stack(result)

class GuidedSwapMomentEngine(MomentVectorEngine):
    def __init__(self,*args,full=False,**kwargs):
        self.full=full
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        super().propose(c,s,x,y,rng)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        return swap_candidates(c[OFF[self.layer]:OFF[self.layer+1]],score,SHAPES[self.layer],self.full)
    def state_dict(self):
        d=super().state_dict();d['full_swap']=self.full;return d
