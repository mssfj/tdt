"""Vectorized forward-only intermediate-output finite differences. No autograd."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import N,OFF,SHAPES,initial,matrices
from experiment_v60 import trace,suffix,sync
KS=[0,1,2,4,8,16,32]
class VectorEngine:
    def __init__(self,layer,batch=128,mode='basis',radius=.05,pool=None):
        self.layer=layer;self.batch=batch;self.mode=mode;self.radius=radius;d=SHAPES[layer][0]
        self.codes=torch.zeros(N,dtype=torch.int8,device='cuda');self.scales=initial(0)[1].cuda()
        self.x=torch.zeros(batch,90,device='cuda');self.y=torch.zeros(batch,dtype=torch.long,device='cuda')
        self.directions=torch.ones(16,batch,d,device='cuda')
        self.basis=torch.eye(d,device='cuda')[:,None,:]
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.run()
        torch.cuda.current_stream().wait_stream(stream);sync()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,pool=pool):self.output,self.gradient=self.run()
    def run(self):
        l=self.layer;b=self.batch;m=matrices(self.codes,self.scales);t=trace(self.x,m);z=t['outputs'][l];d=z.shape[-1]
        eps=self.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
        dirs=self.basis if self.mode=='basis' else self.directions
        p=dirs.shape[0]
        perturb=eps[None,:,:]*dirs
        outputs=torch.cat([z[None,:,:]+perturb,z[None,:,:]-perturb],0)
        logits=suffix(outputs,l,t,m)
        losses=F.cross_entropy(logits.reshape(-1,10),self.y.repeat(2*p),reduction='none').view(2,p,b)
        directional=(losses[0]-losses[1])/(2*eps.T)
        estimate=directional.T if self.mode=='basis' else (directional[:,:,None]*dirs).mean(0)
        g=(estimate.T@t['inputs'][l]/b*self.scales[l]).flatten();base=self.codes[OFF[l]:OFF[l+1]].float()
        costs=torch.stack([torch.where(base>-1,-g,torch.inf),torch.where(base<1,g,torch.inf)],1)
        values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32];direction=(2*edge[ix].float()-1)*(values[ix]<0)
        result=[]
        for k in KS:
            target=base.clone();target.scatter_add_(0,ix[:k],direction[:k]);result.append(target.to(torch.int8))
        return torch.stack(result),g
    def load(self,c,s,x,y,rng):
        self.codes.copy_(c);self.scales.copy_(s);self.x.copy_(x);self.y.copy_(y)
        if self.mode!='basis':self.directions.copy_(torch.from_numpy(rng.choice([-1.,1.],self.directions.shape).astype(np.float32)))
    def propose(self,c,s,x,y,rng):
        self.load(c,s,x,y,rng);self.graph.replay();return self.output
