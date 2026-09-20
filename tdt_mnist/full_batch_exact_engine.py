"""Ordinary-FP32 direct edge losses: recompute changed layer and sequential suffix."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,SHAPES,matrices,quant,norm
from forward_coordinate_engine_v2 import model_trace,activate,KS
from suffix_direct_engine_v4 import DirectEngine

def suffix(output,layer,t,mats,kind):
    def lin(z,i):return F.linear(quant(z),mats[i])
    if layer==15:return output
    if layer==0:h=output;start=0
    elif layer%2:
        b=(layer-1)//2;h=t['residuals'][b]+.5*lin(activate(output,kind),layer+1);start=b+1
    else:
        b=(layer-2)//2;h=t['residuals'][b]+.5*output;start=b+1
    for b in range(start,7):h=h+.5*lin(activate(lin(norm(h),1+2*b),kind),2+2*b)
    return lin(norm(h),15)

class FullBatchExactEngine(DirectEngine):
    def __init__(self,*args,**kwargs):
        self.mask=torch.ones(kwargs.get('batch',128),device='cuda')
        super().__init__(*args,**kwargs)
    def loss(self,logits):
        return (F.cross_entropy(logits,self.y,reduction='none')*self.mask).sum()/self.mask.sum()
    @torch.no_grad()
    def propose(self,c,s,x,y,rng):
        self.codes.copy_(c);self.scales.copy_(s)
        indices=rng.choice(OFF[self.layer+1]-OFF[self.layer],self.count,replace=False);self.indices.copy_(torch.from_numpy(indices));total=np.zeros((self.count,2),np.float64)
        for start in range(0,len(x),self.batch):
            n=min(self.batch,len(x)-start);ix=np.arange(start,start+n)
            if n<self.batch:ix=np.pad(ix,(0,self.batch-n),mode='edge')
            self.x.copy_(x[ix]);self.y.copy_(y[ix]);self.mask.fill_(1);self.mask[n:]=0;self.graph.replay()
            total+=n*self.gradient.cpu().numpy().astype(np.float64)
        total/=len(x);self.last_full_indices=indices;self.last_full_differences=total
        base=c[OFF[self.layer]:OFF[self.layer+1]];cur=base[torch.as_tensor(indices,device='cuda')].cpu().numpy()
        alternatives=np.stack([np.where(cur==-1,0,-1),np.where(cur==1,0,1)],1);edge=total.argmin(1);values=total[np.arange(self.count),edge];order=np.argsort(values,kind='stable')[:32];order=order[values[order]<-self.min_gain];results=[]
        for k in KS:
            out=base.clone();chosen=order[:k];out[torch.as_tensor(indices[chosen],device='cuda')]=torch.as_tensor(alternatives[chosen,edge[chosen]],device='cuda',dtype=out.dtype);results.append(out)
        return torch.stack(results)

    def run(self):
        l=self.layer;m=matrices(self.codes,self.scales);t=model_trace(self.x,m,self.activation);base=self.codes[OFF[l]:OFF[l+1]];cur=base[self.indices]
        target=torch.stack([torch.where(cur==-1,0,-1),torch.where(cur==1,0,1)],1).flatten().to(base.dtype) if self.full_state else torch.stack([(cur-1).clamp_min(-1),(cur+1).clamp_max(1)],1).flatten()
        ix=self.indices.repeat_interleave(2);delta=target.float()-base[ix].float();baseline=self.loss(t['logits']);losses=[]
        for j in range(2*self.count):
            changed=m[l].clone();changed.view(-1).scatter_(0,ix[j:j+1],target[j:j+1].float()*self.scales[l])
            z=F.linear(t['inputs'][l],changed)
            losses.append(self.loss(suffix(z,l,t,m,self.activation))-baseline)
        diff=torch.stack(losses).view(self.count,2);diff=torch.where(delta.view(self.count,2)!=0,diff,torch.inf)
        values,edge=diff.min(1);order=torch.argsort(values,stable=True)[:32];indices=self.indices[order];dest=target.view(self.count,2)[order,edge[order]]
        dest=torch.where(values[order]<-self.min_gain,dest,base[indices]);results=[]
        for k in KS:
            c=base.clone();c[indices[:k]]=dest[:k];results.append(c)
        return torch.stack(results),diff
