"""Shared ordinary-forward CE and margin decision scores, including real tail shapes."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import matrices
from forward_coordinate_engine_v2 import model_forward
from diagnose_v60_e127 import Evaluator

def scores_from_logits(z,y):
 other=z.clone();other.scatter_(1,y[:,None],-torch.inf)
 negative_margin=other.max(1).values-z.gather(1,y[:,None]).squeeze(1)
 return torch.stack([F.cross_entropy(z,y,reduction='none'),F.softplus(negative_margin),torch.sigmoid(negative_margin)],1),z.argmax(1)

def numpy_scores(z,y):
 z=z.astype(np.float64);mx=z.max(1);ce=mx+np.log(np.exp(z-mx[:,None]).sum(1))-z[np.arange(len(y)),y];other=z.copy();other[np.arange(len(y)),y]=-np.inf;v=other.max(1)-z[np.arange(len(y)),y]
 return np.stack([ce,np.logaddexp(0,v),np.exp(-np.logaddexp(0,-v))],1),z.argmax(1)

def audit_scores():
 rng=np.random.default_rng(1380000);cases=0
 for scale in [0,.01,1,10,100]:
  z=rng.normal(size=(127,10)).astype(np.float32)*scale;y=rng.integers(0,10,127)
  for shift in [0,3]:
   zz=z+shift;a,p=scores_from_logits(torch.from_numpy(zz),torch.from_numpy(y));b,q=numpy_scores(zz,y);assert np.allclose(a.numpy(),b,atol=3e-5,rtol=1e-6) and np.array_equal(p.numpy(),q);cases+=len(y)
 return dict(passed=True,numpy_cases=cases)

class MarginEvaluator(Evaluator):
 def run(self):return scores_from_logits(model_forward(self.x,matrices(self.c,self.s),'relu'),self.y)
 @torch.no_grad()
 def scores(self,c,s,x,y,independent=False):
  self.c.copy_(c);self.s.copy_(s);loss=[];pred=[]
  for start in range(0,len(x),self.batch):
   xx,yy=x[start:start+self.batch],y[start:start+self.batch]
   if len(xx)==self.batch:
    self.x.copy_(xx);self.y.copy_(yy);self.graph.replay()
    if start==0:
     a,b=self.run();assert torch.equal(a,self.loss) and torch.equal(b,self.pred)
    a,b=self.loss,self.pred
   else:a,b=scores_from_logits(model_forward(xx,matrices(c,s),'relu'),yy)
   aa=a.cpu().numpy().copy();bb=b.cpu().numpy().astype(np.uint8)
   if independent:
    z=model_forward(xx,matrices(c,s),'relu');ref,pp=numpy_scores(z.cpu().numpy(),yy.cpu().numpy());assert np.allclose(aa,ref,atol=3e-5,rtol=1e-6) and np.array_equal(bb,pp)
   loss.append(aa);pred.append(bb)
  return np.concatenate(loss),np.concatenate(pred)
 def full(self,c,s,x,y):
  a,b=self.scores(c,s,x,y);return a[:,0],b
