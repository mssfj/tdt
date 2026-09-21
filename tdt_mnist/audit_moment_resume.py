"""Check exact saved-statistic restoration and one independently computed update."""
import numpy as np
import torch
from experiment_v59 import dump
@torch.no_grad()
def audit_resume(engines,states,c,s,x,y,batch,out):
    rng=np.random.default_rng(1050000);rows=[]
    for l,(e,st) in enumerate(zip(engines,states)):
        assert st['moment']=='rms' and st['t']>0
        assert torch.equal(e.first.cpu(),st['first']) and torch.equal(e.second.cpu(),st['second']) and e.t==st['t']
        assert bool(torch.isfinite(e.first).all()) and bool(torch.isfinite(e.second).all()) and bool((e.second>=0).all())
        e.propose(c,s,x[:batch],y[:batch],rng);g=e.gradient.cpu().numpy().astype(np.float64)
        f=.9*st['first'].numpy().astype(np.float64)+.1*g
        v=.99*st['second'].numpy().astype(np.float64)+.01*g*g
        assert np.allclose(e.first.cpu().numpy(),f,rtol=1e-5,atol=1e-10)
        assert np.allclose(e.second.cpu().numpy(),v,rtol=1e-5,atol=1e-10)
        assert e.t==st['t']+1
        e.first.copy_(st['first']);e.second.copy_(st['second']);e.t=st['t']
        assert torch.equal(e.first.cpu(),st['first']) and torch.equal(e.second.cpu(),st['second'])
        rows.append(dict(layer=l,saved_t=st['t'],restored_exact=True,next_update_numpy=True))
    dump(out/'resume_audit.json',dict(passed=True,rows=rows))
