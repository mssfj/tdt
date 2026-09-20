"""Disjoint same-row ternary swaps, preserving each row's code counts."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,SHAPES,matrices
from forward_coordinate_engine_v2 import model_trace,KS
from exact_suffix_direct_engine import suffix
from full_batch_exact_engine import FullBatchExactEngine
class SwapEngine(FullBatchExactEngine):
    def __init__(self,layer,**kwargs):
        width=SHAPES[layer][1];perrow=width//2
        pairs=[[int(j//perrow)*width+2*(j%perrow),int(j//perrow)*width+2*(j%perrow)+1] for j in range(64)]
        self.pair_indices=torch.tensor(pairs,device='cuda')
        super().__init__(layer,count=64,**kwargs)
    def run(self):
        l=self.layer;m=matrices(self.codes,self.scales);t=model_trace(self.x,m,self.activation);base=self.codes[OFF[l]:OFF[l+1]];cur=base[self.pair_indices];ref=self.loss(t['logits']);costs=[]
        for j in range(64):
            changed=m[l].clone();changed.view(-1).scatter_(0,self.pair_indices[j],cur[j].flip(0).float()*self.scales[l])
            z=F.linear(t['inputs'][l],changed);costs.append(self.loss(suffix(z,l,t,m,self.activation))-ref)
        costs=torch.stack(costs);order=torch.argsort(costs,stable=True)[:32];dest=torch.where((costs[order]<-self.min_gain)[:,None],cur[order].flip(1),cur[order]);result=[]
        for k in KS:
            cc=base.clone();cc[self.pair_indices[order[:k]].flatten()]=dest[:k].flatten();result.append(cc)
        return torch.stack(result),costs
    def load(self,c,s,x,y,rng):
        self.codes.copy_(c);self.scales.copy_(s);self.x.copy_(x);self.y.copy_(y)
        width=SHAPES[self.layer][1];values=c[OFF[self.layer]:OFF[self.layer+1]].view(SHAPES[self.layer]).cpu().numpy();available=[list(range(width)) for _ in range(len(values))];pairs=[]
        for _ in range(64):
            rows=[r for r,a in enumerate(available) if len(a)>=2 and len(np.unique(values[r,a]))>=2]
            if not rows:rows=[r for r,a in enumerate(available) if len(a)>=2]
            row=int(rng.choice(rows));i=int(rng.choice(available[row]));other=[j for j in available[row] if values[row,j]!=values[row,i]]
            if not other:other=[j for j in available[row] if j!=i]
            j=int(rng.choice(other));available[row].remove(i);available[row].remove(j);pairs.append([row*width+i,row*width+j])
        self.pair_indices.copy_(torch.tensor(pairs,device='cuda'));self.mask.fill_(1)
    @torch.no_grad()
    def propose(self,c,s,x,y,rng):
        take=np.arange(min(len(x),self.batch));take=np.pad(take,(0,self.batch-len(take)),mode='edge');self.load(c,s,x[take],y[take],rng);total=np.zeros(64,np.float64)
        for start in range(0,len(x),self.batch):
            n=min(self.batch,len(x)-start);ix=np.arange(start,start+n)
            if n<self.batch:ix=np.pad(ix,(0,self.batch-n),mode='edge')
            self.x.copy_(x[ix]);self.y.copy_(y[ix]);self.mask.fill_(1);self.mask[n:]=0;self.graph.replay();total+=n*self.gradient.cpu().numpy().astype(np.float64)
        total/=len(x);self.last_full_costs=total;order=np.argsort(total,kind='stable')[:32];order=order[total[order]<-self.min_gain];base=c[OFF[self.layer]:OFF[self.layer+1]];cur=base[self.pair_indices];result=[]
        for k in KS:
            cc=base.clone();groups=torch.as_tensor(order[:k],device='cuda');cc[self.pair_indices[groups].flatten()]=cur[groups].flip(1).flatten();result.append(cc)
        return torch.stack(result)
