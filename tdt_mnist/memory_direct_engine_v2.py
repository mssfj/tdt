"""State-conditioned edge evidence; statistics never become model weights."""
import numpy as np
import torch
from experiment_v59 import OFF
from suffix_direct_engine_v4 import DirectEngine
from forward_coordinate_engine_v2 import KS
class MemoryDirectEngine(DirectEngine):
    def __init__(self,*args,beta=0.,**kwargs):
        self.beta=beta
        super().__init__(*args,**kwargs)
        n=OFF[self.layer+1]-OFF[self.layer]
        self.evidence=np.full((n,2),np.inf)
        self.states=np.full(n,3,dtype=np.int8)
        self.seen=np.zeros(n,dtype=bool)
    def propose(self,c,s,x,y,rng):
        base=c[OFF[self.layer]:OFF[self.layer+1]].cpu().numpy()
        invalid=self.states!=base
        self.evidence[invalid]=np.inf;self.seen[invalid]=False
        # Refresh half the best remembered coordinates, explore half afresh.
        rank=np.argsort(self.evidence.min(1),kind='stable')
        known=rank[np.isfinite(self.evidence.min(1)[rank])][:32]
        rest=np.setdiff1d(np.arange(len(base)),known,assume_unique=True)
        ix=np.concatenate([known,rng.choice(rest,self.count-len(known),replace=False)])
        self.codes.copy_(c);self.scales.copy_(s);self.x.copy_(x);self.y.copy_(y)
        self.indices.copy_(torch.from_numpy(ix));self.graph.replay()
        fresh=self.gradient.cpu().numpy().copy()
        old=self.evidence[ix]
        finite=np.isfinite(old)&np.isfinite(fresh)
        blended=fresh.copy();blended[finite]=self.beta*old[finite]+(1-self.beta)*fresh[finite]
        self.evidence[ix]=blended;self.states[ix]=base[ix];self.seen[ix]=True
        edge=blended.argmin(1);values=blended[np.arange(self.count),edge]
        order=np.argsort(values,kind='stable')[:32];chosen=ix[order]
        if self.full_state:
            cur=base[chosen];dest=np.stack([np.where(cur==-1,0,-1),np.where(cur==1,0,1)],1)[np.arange(len(chosen)),edge[order]].astype(np.int8)
        else:
            dest=np.clip(base[chosen]+2*edge[order]-1,-1,1).astype(np.int8)
        dest=np.where(values[order]<-self.min_gain,dest,base[chosen])
        result=[]
        for k in KS:
            z=base.copy();z[chosen[:k]]=dest[:k];result.append(z)
        return torch.from_numpy(np.stack(result)).to(c.device)
    def state_dict(self):
        return dict(beta=self.beta,evidence=self.evidence.copy(),states=self.states.copy(),seen=self.seen.copy())
