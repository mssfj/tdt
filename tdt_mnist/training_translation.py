"""Fixed train-only fractional translations after 9x10 pooling."""
import numpy as np
import torch
import torch.nn.functional as F
@torch.no_grad()
def augment(x,amount,seed=790000):
    assert x.shape[1]==90 and amount in [.25,.5]
    rng=np.random.default_rng(seed);directions=rng.choice(5,len(x),p=[.5,.125,.125,.125,.125])
    offsets=np.array([[0,0],[amount,0],[-amount,0],[0,amount],[0,-amount]],np.float32)[directions]
    theta=torch.zeros(len(x),2,3,device=x.device);theta[:,0,0]=theta[:,1,1]=1
    theta[:,0,2]=torch.from_numpy(offsets[:,0]).to(x.device)*(2/10);theta[:,1,2]=torch.from_numpy(offsets[:,1]).to(x.device)*(2/9)
    raw=(x.view(-1,1,9,10)*.3081+.1307).clamp(0,1)
    grid=F.affine_grid(theta,raw.shape,align_corners=False)
    shifted=F.grid_sample(raw,grid,mode='bilinear',padding_mode='zeros',align_corners=False)
    result=((shifted-.1307)/.3081).view(-1,90)
    mask=torch.from_numpy(directions==0).to(x.device);result[mask]=x[mask]
    assert torch.equal(result[mask],x[mask]) and bool(torch.isfinite(result).all())
    return result,dict(amount_pooled_pixels=amount,seed=seed,counts=np.bincount(directions,minlength=5).tolist(),only_training=True)
