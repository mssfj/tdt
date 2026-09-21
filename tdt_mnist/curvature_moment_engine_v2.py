"""Finite-difference diagonal second response for discrete proposals."""
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices
from forward_coordinate_engine_v2 import VectorEngine,model_trace,stable_suffix,KS
from moment_vector_engine import MomentVectorEngine
from budget_moment_engine import budget_candidates

def responses(plus,minus,center,eps,x,scale):
    # plus/minus: output coordinate by example; eps: example vector.
    first=(plus-minus)/(2*eps[None,:])
    second=(plus+minus-2*center[None,:])/eps[None,:].square()
    g=first@x/len(x)*scale
    h=(second@x.square()/len(x)*scale.square()).clamp_min(0)
    return g.flatten(),h.flatten()

def curvature_candidates(base,g,h,penalty):
    costs=torch.stack([torch.where(base>-1,-g+.5*penalty*h,torch.inf),torch.where(base<1,g+.5*penalty*h,torch.inf)],1)
    values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32];delta=(2*edge[ix]-1)*(values[ix]<0)
    result=[]
    for k in KS:
        z=base.clone();z[ix[:k]]=(z[ix[:k]].long()+delta[:k]).to(torch.int8);result.append(z)
    return torch.stack(result)

class CurvatureMomentEngine(MomentVectorEngine):
    def __init__(self,layer,*args,penalty=1.,**kwargs):
        self.penalty=penalty
        self.curvature=torch.zeros(OFF[layer+1]-OFF[layer],device='cuda')
        super().__init__(layer,*args,moment='rms',**kwargs)
        self.moment='curvature'
    def run(self):
        l=self.layer;b=self.batch;m=matrices(self.codes,self.scales);t=model_trace(self.x,m,self.activation);z=t['outputs'][l];d=z.shape[-1]
        eps=self.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
        perturb=eps[None,:,:]*self.basis
        logits=stable_suffix(torch.cat([z[None,:,:]+perturb,z[None,:,:]-perturb],0),l,t,m,self.activation,self.codes,self.scales)
        losses=F.cross_entropy(logits.reshape(-1,10),self.y.repeat(2*d),reduction='none').view(2,d,b)
        center=F.cross_entropy(stable_suffix(z,l,t,m,self.activation,self.codes,self.scales),self.y,reduction='none')
        g,h=responses(losses[0],losses[1],center,eps[:,0],t['inputs'][l],self.scales[l])
        self.curvature.copy_(h)
        base=self.codes[OFF[l]:OFF[l+1]]
        return budget_candidates(base,g,KS),g
    def propose(self,c,s,x,y,rng):
        VectorEngine.propose(self,c,s,x,y,rng)
        self.t+=1;self.first.mul_(.9).add_(self.gradient,alpha=.1);self.second.mul_(.9).add_(self.curvature,alpha=.1)
        g=self.first/(1-.9**self.t);h=self.second/(1-.9**self.t)
        return curvature_candidates(c[OFF[self.layer]:OFF[self.layer+1]],g,h,self.penalty)
    def state_dict(self):
        d=super().state_dict();d.update(penalty=self.penalty,second_statistic='nonnegative_finite_difference_diagonal',second_beta=.9);return d
