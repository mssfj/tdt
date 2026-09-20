"""Damped input-second-moment correction for forward-only discrete proposals."""
import torch
from experiment_v59 import OFF,SHAPES,matrices
from forward_coordinate_engine_v2 import VectorEngine,model_trace,KS
from moment_vector_engine import MomentVectorEngine

def correct_direction(g,x,damping):
    # Uncentered second moment, not centered covariance.
    C=x.T@x/len(x)
    mu=C.diagonal().mean().clamp_min(1e-6)
    H=C+torch.eye(C.shape[0],device=C.device,dtype=C.dtype)*(damping*mu)
    L,info=torch.linalg.cholesky_ex(H,check_errors=False)
    corrected=torch.cholesky_solve(g.T.contiguous(),L).T
    return corrected,H,info

class InputMetricMomentEngine(MomentVectorEngine):
    def __init__(self,*args,damping=1.,**kwargs):
        assert damping>0
        self.damping=damping
        super().__init__(*args,moment='rms',**kwargs)
    def propose(self,c,s,x,y,rng):
        VectorEngine.propose(self,c,s,x,y,rng)
        inputs=model_trace(x,matrices(c,s),self.activation)['inputs'][self.layer]
        g=self.gradient.view(SHAPES[self.layer])
        corrected,H,info=correct_direction(g,inputs,self.damping)
        if int(info)!=0 or not bool(torch.isfinite(corrected).all()):raise RuntimeError('input metric solve failed')
        self.preconditioned_gradient=corrected.flatten();self.metric=H
        g=self.preconditioned_gradient
        self.t+=1;self.first.mul_(.9).add_(g,alpha=.1);self.second.mul_(.99).addcmul_(g,g,value=.01)
        score=(self.first/(1-.9**self.t))/((self.second/(1-.99**self.t)).sqrt()+1e-8)
        base=c[OFF[self.layer]:OFF[self.layer+1]]
        costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1)
        values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32];delta=(2*edge[ix]-1)*(values[ix]<0)
        result=[]
        for k in KS:
            z=base.clone();z[ix[:k]]=(z[ix[:k]].long()+delta[:k]).to(torch.int8);result.append(z)
        return torch.stack(result)
    def state_dict(self):
        state=super().state_dict();state['damping']=self.damping;return state
