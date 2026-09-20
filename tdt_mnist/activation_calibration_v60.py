"""Discrete global SiLU shape calibration; no weight changes or gradients."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import CandidateEvaluator,OFF,SHAPES,matrices,norm,quant
from forward_coordinate_engine_v2 import activate
KINDS=['relu','leaky01','leaky05','silu','beta0.8','beta1.25','beta1.5','beta2.0']
def forward(x,mats,kind):
    def act(z):
        if kind.startswith('beta'):
            beta=float(kind[4:]);return F.silu(z*beta)/beta
        return activate(z,kind)
    h=F.linear(quant(x),mats[0])
    for b in range(7):h=h+.5*F.linear(quant(act(F.linear(quant(norm(h)),mats[1+2*b]))),mats[2+2*b])
    return F.linear(quant(norm(h)),mats[15])
class CalibrationEvaluator(CandidateEvaluator):
    def __init__(self,batch=8192):
        self.mask=torch.ones(batch,device='cuda');super().__init__(len(KINDS),batch,.5,sequential=True)
    def run(self):
        result=[]
        for j,kind in enumerate(KINDS):
            m=[self.weights[j,OFF[i]:OFF[i+1]].view(shape) for i,shape in enumerate(SHAPES)]
            losses=F.cross_entropy(forward(self.x[j],m,kind),self.y[j],reduction='none')
            result.append((losses*self.mask).sum()/self.mask.sum())
        return torch.stack(result)
    @torch.no_grad()
    def all_losses(self,c,s,x,y):
        total=np.zeros(self.p,np.float64)
        for start in range(0,len(x),self.batch):
            n=min(self.batch,len(x)-start);ix=np.arange(start,start+n)
            if n<self.batch:ix=np.pad(ix,(0,self.batch-n),mode='edge')
            self.mask.fill_(1);self.mask[n:]=0
            total+=n*self.losses(c,s,None,None,x,y,np.tile(ix,(self.p,1))).astype(np.float64)
        return total/len(x)
@torch.no_grad()
def evaluate(c,s,data,kind):
    m=matrices(c,s);x,y=data;total=correct=0
    for start in range(0,len(x),256):
        logits=forward(x[start:start+256],m,kind);total+=float(F.cross_entropy(logits,y[start:start+256],reduction='sum'));correct+=int((logits.argmax(-1)==y[start:start+256]).sum())
    return dict(loss=total/len(x),accuracy=correct/len(x),n=len(x))
