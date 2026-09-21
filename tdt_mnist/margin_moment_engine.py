"""Finite differences of objective-scaled CE for proposals; actual acceptance remains CE."""
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices
from forward_coordinate_engine_v2 import model_trace,stable_suffix,KS
from moment_vector_engine import MomentVectorEngine

def proposal_loss(logits,labels,objective):
    if objective=='ce':return F.cross_entropy(logits,labels,reduction='none')
    correct=logits.gather(1,labels[:,None]).squeeze(1)
    rivals=logits.clone();rivals.scatter_(1,labels[:,None],-torch.inf)
    margin=rivals.max(1).values-correct
    if objective=='softplus':return F.softplus(margin)
    if objective=='sigmoid':return torch.sigmoid(margin)
    raise ValueError(objective)

class MarginMomentEngine(MomentVectorEngine):
    def __init__(self,*args,objective='ce',**kwargs):
        self.objective=objective;self.beta=.9
        super().__init__(*args,moment='rms',**kwargs)
    def state_dict(self):
        d=super().state_dict();d['objective']=self.objective;return d
    def run(self):
        l=self.layer;b=self.batch;m=matrices(self.codes,self.scales);t=model_trace(self.x,m,self.activation);z=t['outputs'][l];d=z.shape[-1]
        eps=self.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
        dirs=self.basis if self.mode=='basis' else self.directions
        p=dirs.shape[0]
        perturb=eps[None,:,:]*dirs
        outputs=torch.cat([z[None,:,:]+perturb,z[None,:,:]-perturb],0)
        logits=stable_suffix(outputs,l,t,m,self.activation,self.codes,self.scales)
        losses=proposal_loss(logits.reshape(-1,10),self.y.repeat(2*p),self.objective).view(2,p,b)
        directional=(losses[0]-losses[1])/(2*eps.T)
        estimate=directional.T if self.mode=='basis' else (directional[:,:,None]*dirs).mean(0)
        g=(estimate.T@t['inputs'][l]/b*self.scales[l]).flatten();base=self.codes[OFF[l]:OFF[l+1]].float()
        costs=torch.stack([torch.where(base>-1,-g,torch.inf),torch.where(base<1,g,torch.inf)],1)
        values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32];direction=(2*edge[ix].float()-1)*(values[ix]<0)
        result=[]
        for k in KS:
            target=base.clone();target.scatter_add_(0,ix[:k],direction[:k]);result.append(target.to(torch.int8))
        return torch.stack(result),g
