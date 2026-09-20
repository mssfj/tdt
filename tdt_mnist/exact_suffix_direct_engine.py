"""Ordinary-FP32 direct edge losses: recompute changed layer and sequential suffix."""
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

class ExactDirectEngine(DirectEngine):
    def run(self):
        l=self.layer;m=matrices(self.codes,self.scales);t=model_trace(self.x,m,self.activation);base=self.codes[OFF[l]:OFF[l+1]];cur=base[self.indices]
        target=torch.stack([torch.where(cur==-1,0,-1),torch.where(cur==1,0,1)],1).flatten().to(base.dtype) if self.full_state else torch.stack([(cur-1).clamp_min(-1),(cur+1).clamp_max(1)],1).flatten()
        ix=self.indices.repeat_interleave(2);delta=target.float()-base[ix].float();baseline=F.cross_entropy(t['logits'],self.y);losses=[]
        for j in range(2*self.count):
            changed=m[l].clone();changed.view(-1).scatter_(0,ix[j:j+1],target[j:j+1].float()*self.scales[l])
            z=F.linear(t['inputs'][l],changed)
            losses.append(F.cross_entropy(suffix(z,l,t,m,self.activation),self.y)-baseline)
        diff=torch.stack(losses).view(self.count,2);diff=torch.where(delta.view(self.count,2)!=0,diff,torch.inf)
        values,edge=diff.min(1);order=torch.argsort(values,stable=True)[:32];indices=self.indices[order];dest=target.view(self.count,2)[order,edge[order]]
        dest=torch.where(values[order]<-self.min_gain,dest,base[indices]);results=[]
        for k in KS:
            c=base.clone();c[indices[:k]]=dest[:k];results.append(c)
        return torch.stack(results),diff
