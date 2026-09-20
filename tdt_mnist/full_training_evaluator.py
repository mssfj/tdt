"""Chunked ordinary-FP32 full-training-set candidate CE, for a future refinement trial."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import CandidateEvaluator,OFF,SHAPES
from forward_coordinate_engine_v2 import model_forward
class FullTrainingEvaluator(CandidateEvaluator):
    def __init__(self,p,batch=8192,activation='silu'):
        self.activation=activation
        self.mask=torch.ones(batch,device='cuda')
        super().__init__(p,batch,.5,sequential=True)
    def run(self):
        result=[]
        for j in range(self.p):
            mats=[self.weights[j,OFF[i]:OFF[i+1]].view(shape) for i,shape in enumerate(SHAPES)]
            losses=F.cross_entropy(model_forward(self.x[j],mats,self.activation),self.y[j],reduction='none')
            result.append((losses*self.mask).sum()/self.mask.sum())
        return torch.stack(result)
    @torch.no_grad()
    def full_losses(self,c,s,indices,targets,x,y):
        total=np.zeros(self.p,np.float64)
        for start in range(0,len(x),self.batch):
            n=min(self.batch,len(x)-start);ix=np.arange(start,start+n)
            if n<self.batch:ix=np.pad(ix,(0,self.batch-n),mode='edge')
            self.mask.fill_(1);self.mask[n:]=0
            total+=n*self.losses(c,s,indices,targets,x,y,np.tile(ix,(self.p,1))).astype(np.float64)
        return total/len(x)
