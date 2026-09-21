from pathlib import Path
import json
import numpy as np
import torch
from curvature_moment_engine_v2 import responses,curvature_candidates

def main():
    rng=np.random.default_rng(88000);b,d,n=17,5,9;z=rng.normal(size=(b,d));x=rng.normal(size=(b,n));a=rng.normal(size=(b,d));q=rng.normal(size=(d,d));H=(q+q.T)/2;eps=rng.uniform(.01,.1,b);scale=.2
    def loss(v):return np.einsum('bi,bi->b',a,v)+.5*np.einsum('bi,ij,bj->b',v,H,v)
    plus=[];minus=[]
    for i in range(d):
        change=np.zeros_like(z);change[:,i]=eps;plus.append(loss(z+change));minus.append(loss(z-change))
    g,h=responses(torch.tensor(np.array(plus)),torch.tensor(np.array(minus)),torch.tensor(loss(z)),torch.tensor(eps),torch.tensor(x),torch.tensor(scale,dtype=torch.float64))
    eg=(a+z@H).T@x/b*scale;eh=np.maximum(np.diag(H)[:,None]*np.mean(x*x,axis=0)[None,:]*scale**2,0)
    assert np.allclose(g.numpy(),eg.ravel(),rtol=1e-9,atol=1e-10) and np.allclose(h.numpy(),eh.ravel(),rtol=1e-9,atol=1e-10)
    base=rng.integers(-1,2,97,dtype=np.int8);gg=rng.normal(size=97);hh=rng.uniform(0,4,97)
    for penalty in [.1,1.]:
        ranked=[]
        for i in range(len(base)):
            choices=[(-gg[i]+.5*penalty*hh[i] if base[i]>-1 else float('inf'),-1),(gg[i]+.5*penalty*hh[i] if base[i]<1 else float('inf'),1)]
            v,delta=min(choices,key=lambda t:t[0]);ranked.append((v,i,delta))
        ranked=sorted(ranked,key=lambda t:t[0])[:32]
        actual=curvature_candidates(torch.tensor(base),torch.tensor(gg),torch.tensor(hh),penalty).numpy()
        for k,row in zip([0,1,2,4,8,16,32],actual):
            ref=base.copy()
            for v,i,delta in ranked[:k]:
                if v<0:ref[i]+=delta
            assert np.array_equal(row,ref)
    result=dict(passed=True,analytic_quadratic_first_second_response=True,numpy_candidate_oracle=True,gradient_max_error=float(np.max(abs(g.numpy()-eg.ravel()))),curvature_max_error=float(np.max(abs(h.numpy()-eh.ravel()))))
    (Path(__file__).parent/'curvature_moment_v2_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
