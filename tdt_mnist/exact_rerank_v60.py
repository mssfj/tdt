"""Ordinary-FP32 finite edge reranking; no latent model parameters."""
import numpy as np
import torch
from forward_coordinate_engine_v2 import KS

def mixed_singles(base,score,rng):
    costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1)
    values,edge=costs.min(1);order=torch.argsort(values,stable=True).cpu().numpy()
    indices=np.concatenate([order[:16],rng.choice(order[32:],16,replace=False)])
    directions=(2*edge[torch.as_tensor(indices,device=base.device)]-1).cpu().numpy()
    targets=base.repeat(33,1)
    for j,(i,d) in enumerate(zip(indices,directions)):targets[j+1,int(i)]+=int(d)
    return targets,indices,directions

def rerank_candidates(base,indices,directions,losses):
    losses=np.asarray(losses);assert losses.shape==(33,) and np.isfinite(losses).all()
    selected=np.argsort(losses[1:],kind='stable');selected=selected[losses[1:][selected]<losses[0]]
    result=[]
    for k in KS:
        z=base.clone()
        for j in selected[:k]:z[int(indices[j])]+=int(directions[j])
        result.append(z)
    return torch.stack(result),selected
