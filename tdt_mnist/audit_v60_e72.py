import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_trace,stable_suffix,model_forward,KS
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    xx,yy=x[:batch],y[:batch];rng=np.random.default_rng(864000);expected=[];m=matrices(c,s);records=[]
    for e in engines:
        e.load(c,s,xx,yy,rng);a,g=e.run();expected.append((a.clone(),g.clone()))
    for l in list(range(16))+list(reversed(range(16))):
        e=engines[l];e.graph.replay();a,g=expected[l];assert torch.equal(a,e.output) and torch.equal(g,e.gradient)
    t=model_trace(xx,m,'relu')
    for l,e in enumerate(engines):
        e.graph.replay();z=t['outputs'][l];eps=.05*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1);estimate=torch.zeros_like(z)
        for j,v in enumerate(e.basis):
            lp=F.cross_entropy(stable_suffix(z+eps*v,l,t,m,'relu',c,s),yy,reduction='none')
            lm=F.cross_entropy(stable_suffix(z-eps*v,l,t,m,'relu',c,s),yy,reduction='none')
            estimate[:,j]=(lp-lm)/(2*eps[:,0])
        g=(estimate.T@t['inputs'][l]/batch*s[l]).flatten()
        rel=float((g-e.gradient).norm()/g.norm().clamp_min(1e-12));assert rel<.01,(l,rel)
        proposals=e.propose(c,s,xx,yy,rng)
        if e.moment in ['raw','momentum']:assert torch.equal(proposals,e.output)
        for k,z2 in zip(KS,proposals):
            base=c[OFF[l]:OFF[l+1]];assert z2.dtype==torch.int8 and bool((z2.abs()<=1).all()) and bool(((z2-base).abs()<=1).all()) and int((z2!=base).sum())<=k
        assert bool(torch.isfinite(e.first).all()) and bool(torch.isfinite(e.second).all())
        record=dict(layer=l,relative_l2=rel)
        if e.moment!='raw':
            g_used=e.preconditioned_gradient if hasattr(e,'preconditioned_gradient') else e.gradient
            assert torch.allclose(e.first,g_used*.1,atol=1e-8,rtol=1e-6)
            assert torch.allclose(e.second,g_used.square()*.01,atol=1e-8,rtol=1e-6)
            if hasattr(e,'metric'):
                shaped=e.preconditioned_gradient.view_as(m[l]);raw=e.gradient.view_as(m[l])
                residual=float((shaped@e.metric-raw).norm()/raw.norm().clamp_min(1e-12));assert residual<1e-3
                alignment=float((shaped*raw).sum());assert alignment>=-1e-9
                record.update(metric_relative_residual=residual,direction_inner_product=alignment)
        e.reset_statistics();records.append(record)
    ref=float(F.cross_entropy(model_forward(xx,m,'relu'),yy))
    for ev in [select,guard]:
        losses=ev.losses(c,s,None,None,x,y,np.tile(np.arange(batch),(ev.p,1)));assert np.max(abs(losses-ref))<1e-6
    dump(out/'audit.json',dict(passed=True,pool_forward_reverse=True,scalar_finite_difference=records))
