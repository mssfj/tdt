"""Direct legal-edge scoring with shared prefix and stable code-product suffix."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,SHAPES,matrices
from forward_coordinate_engine_v2 import VectorEngine,model_trace,stable_suffix,KS
class DirectEngine(VectorEngine):
    def __init__(self,layer,batch=128,count=64,activation='relu'):
        self.count=count
        self.indices=torch.arange(count,device='cuda')
        super().__init__(layer,batch=batch,mode='direct',activation=activation)
    def run(self):
        l=self.layer;b=self.batch;w=SHAPES[l][1];m=matrices(self.codes,self.scales)
        t=model_trace(self.x,m,self.activation);z=t['outputs'][l];base=self.codes[OFF[l]:OFF[l+1]]
        cur=base[self.indices];target=torch.stack([(cur-1).clamp_min(-1),(cur+1).clamp_max(1)],1).flatten()
        idx=self.indices.repeat_interleave(2);delta=target.float()-base[idx].float()
        outputs=z[None,:,:].expand(2*self.count+1,-1,-1).clone()
        changes=(t['inputs'][l][:,idx%w].T*delta[:,None]*self.scales[l])
        outputs[1:].scatter_add_(2,(idx//w)[:,None,None].expand(-1,b,1),changes[:,:,None])
        logits=stable_suffix(outputs,l,t,m,self.activation,self.codes,self.scales)
        losses=F.cross_entropy(logits.reshape(-1,10),self.y.repeat(2*self.count+1),reduction='none').view(2*self.count+1,b).mean(1)
        differences=(losses[1:]-losses[0]).view(self.count,2)
        differences=torch.where(delta.view(self.count,2)!=0,differences,torch.inf)
        values,edge=differences.min(1);order=torch.argsort(values,stable=True)[:32]
        indices=self.indices[order];dest=target.view(self.count,2)[order,edge[order]]
        dest=torch.where(values[order]<-1e-5,dest,base[indices])
        results=[]
        for k in KS:
            c=base.clone();c[indices[:k]]=dest[:k];results.append(c)
        return torch.stack(results),differences
    def load(self,c,s,x,y,rng):
        self.codes.copy_(c);self.scales.copy_(s);self.x.copy_(x);self.y.copy_(y)
        self.indices.copy_(torch.from_numpy(rng.choice(OFF[self.layer+1]-OFF[self.layer],self.count,replace=False)))
