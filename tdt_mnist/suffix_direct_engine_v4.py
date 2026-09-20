"""Direct legal-edge scoring with shared prefix and stable code-product suffix."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import N,OFF,SHAPES,matrices,initial
from forward_coordinate_engine_v2 import VectorEngine,model_trace,stable_suffix,KS
class DirectEngine(VectorEngine):
    def __init__(self,layer,batch=128,count=64,activation='silu',full_state=False,pool=None,min_gain=1e-5):
        self.min_gain=min_gain
        self.count=count;self.layer=layer;self.batch=batch;self.activation=activation;self.full_state=full_state
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        self.indices=torch.arange(count,device='cuda')
        self.codes=torch.zeros(N,dtype=torch.int8,device='cuda');self.scales=initial(0)[1].cuda()
        self.x=torch.zeros(batch,90,device='cuda');self.y=torch.zeros(batch,dtype=torch.long,device='cuda')
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.run()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,pool=pool):self.output,self.gradient=self.run()
    def run(self):
        l=self.layer;b=self.batch;w=SHAPES[l][1];m=matrices(self.codes,self.scales)
        t=model_trace(self.x,m,self.activation);z=t['outputs'][l];base=self.codes[OFF[l]:OFF[l+1]]
        cur=base[self.indices]
        target=torch.stack([torch.where(cur==-1,0,-1),torch.where(cur==1,0,1)],1).flatten() if self.full_state else torch.stack([(cur-1).clamp_min(-1),(cur+1).clamp_max(1)],1).flatten()
        idx=self.indices.repeat_interleave(2);target=target.to(base.dtype);delta=target.float()-base[idx].float()
        outputs=z[None,:,:].expand(2*self.count+1,-1,-1).clone()
        changes=(t['inputs'][l][:,idx%w].T*delta[:,None]*self.scales[l])
        outputs[1:].scatter_add_(2,(idx//w)[:,None,None].expand(-1,b,1),changes[:,:,None])
        logits=stable_suffix(outputs,l,t,m,self.activation,self.codes,self.scales)
        losses=F.cross_entropy(logits.reshape(-1,10),self.y.repeat(2*self.count+1),reduction='none').view(2*self.count+1,b).mean(1)
        differences=(losses[1:]-losses[0]).view(self.count,2)
        differences=torch.where(delta.view(self.count,2)!=0,differences,torch.inf)
        values,edge=differences.min(1);order=torch.argsort(values,stable=True)[:32]
        indices=self.indices[order];dest=target.view(self.count,2)[order,edge[order]]
        dest=torch.where(values[order]<-self.min_gain,dest,base[indices])
        results=[]
        for k in KS:
            c=base.clone();c[indices[:k]]=dest[:k];results.append(c)
        return torch.stack(results),differences
    def load(self,c,s,x,y,rng):
        self.codes.copy_(c);self.scales.copy_(s);self.x.copy_(x);self.y.copy_(y)
        self.indices.copy_(torch.from_numpy(rng.choice(OFF[self.layer+1]-OFF[self.layer],self.count,replace=False)))
