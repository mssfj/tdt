import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_trace,stable_suffix,model_forward,KS
@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    xx,yy=x[:batch],y[:batch];rng=np.random.default_rng(864000);expected=[];curvatures={};m=matrices(c,s);records=[]
    for e in engines:
        e.load(c,s,xx,yy,rng);ptr=e.curvature.data_ptr() if hasattr(e,'curvature') else None
        a,g=e.run();expected.append((a.clone(),g.clone()))
        if ptr is not None:assert e.curvature.data_ptr()==ptr
        if hasattr(e,"curvature"):curvatures[e.layer]=e.curvature.clone()
    for l in list(range(16))+list(reversed(range(16))):
        e=engines[l];e.graph.replay();a,g=expected[l];assert torch.equal(a,e.output) and torch.equal(g,e.gradient)
        if l in curvatures:assert torch.equal(curvatures[l],e.curvature)
    t=model_trace(xx,m,'relu')
    for l,e in enumerate(engines):
        e.graph.replay();z=t['outputs'][l];eps=e.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1);estimate=torch.zeros_like(z);second_estimate=torch.zeros_like(z)
        center=F.cross_entropy(stable_suffix(z,l,t,m,'relu',c,s),yy,reduction='none')
        for j,v in enumerate(e.basis):
            lp=F.cross_entropy(stable_suffix(z+eps*v,l,t,m,'relu',c,s),yy,reduction='none')
            lm=F.cross_entropy(stable_suffix(z-eps*v,l,t,m,'relu',c,s),yy,reduction='none')
            estimate[:,j]=(lp-lm)/(2*eps[:,0])
            second_estimate[:,j]=(lp+lm-2*center)/eps[:,0].square()
        g=(estimate.T@t['inputs'][l]/batch*s[l]).flatten()
        rel=float((g-e.gradient).norm()/g.norm().clamp_min(1e-12));assert rel<.01,(l,rel)
        curvature_rel=None
        if hasattr(e,'curvature'):
            expected_h=(second_estimate.T@t['inputs'][l].square()/batch*s[l].square()).clamp_min(0).flatten()
            curvature_rel=float((expected_h-e.curvature).norm()/expected_h.norm().clamp_min(1e-8));assert curvature_rel<.01,(l,curvature_rel)
        proposals=e.propose(c,s,xx,yy,rng)
        if e.moment in ['raw','momentum']:assert torch.equal(proposals,e.output)
        for k,z2 in zip(KS,proposals):
            base=c[OFF[l]:OFF[l+1]];assert z2.dtype==torch.int8 and bool((z2.abs()<=1).all()) and bool(((z2-base).abs()<=1).all()) and int((z2!=base).sum())<=k
        assert bool(torch.isfinite(e.first).all()) and bool(torch.isfinite(e.second).all())
        if e.moment!='raw':
            assert torch.allclose(e.first,e.gradient*.1,atol=1e-8,rtol=1e-6)
            expected_second=e.curvature*.1 if hasattr(e,'curvature') else e.gradient.square()*.01
            assert torch.allclose(e.second,expected_second,atol=1e-8,rtol=1e-6)
        e.reset_statistics();records.append(dict(layer=l,relative_l2=rel,curvature_relative_l2=curvature_rel))
    ref=float(F.cross_entropy(model_forward(xx,m,'relu'),yy))
    for ev in [select,guard]:
        losses=ev.losses(c,s,None,None,x,y,np.tile(np.arange(batch),(ev.p,1)));assert np.max(abs(losses-ref))<1e-6
    for e in engines:
        if hasattr(e,'curvature'):
            ptr=e.curvature.data_ptr();e.load(c,s,x[batch:2*batch],y[batch:2*batch],rng)
            ea,eg=e.run();ea=ea.clone();eg=eg.clone();eh=e.curvature.clone()
            assert e.curvature.data_ptr()==ptr
            e.graph.replay()
            assert e.curvature.data_ptr()==ptr and torch.equal(e.curvature,eh) and torch.equal(e.gradient,eg) and torch.equal(e.output,ea)
            e.load(c,s,xx,yy,rng);e.graph.replay();e.reset_statistics()
    dump(out/'audit.json',dict(passed=True,pool_forward_reverse=True,stable_curvature_buffer=True,changed_batch_graph_eager=True,scalar_finite_difference=records))
