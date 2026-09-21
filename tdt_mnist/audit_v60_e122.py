import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,SHAPES,matrices,dump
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
        e.graph.replay();z=t['outputs'][l];eps=e.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1);estimate=torch.zeros_like(z)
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
        if e.moment!='raw':
            assert torch.allclose(e.first,e.gradient*(1-e.beta),atol=1e-8,rtol=1e-6)
            assert torch.allclose(e.second,e.gradient.square()*.01,atol=1e-8,rtol=1e-6)
        raw=((e.first/(1-.9**e.t))/((e.second/(1-.99**e.t)).sqrt()+1e-8)).reshape(SHAPES[l]).cpu().numpy().astype(np.float64)
        scale=np.maximum(np.sqrt(np.mean(raw*raw,axis=1,keepdims=True)),1e-8)
        oracle=raw/(scale**e.power)
        assert np.allclose(e.adjusted_score.cpu().numpy(),oracle.flatten(),rtol=1e-5,atol=1e-7)
        # Independent legal-edge enumeration using the actual FP32 score avoids rounding-tie ambiguity.
        base=c[OFF[l]:OFF[l+1]].cpu().numpy();score=e.adjusted_score.cpu().numpy()
        edges=[]
        for i,(v,q) in enumerate(zip(base,score)):
            choices=[]
            if v>-1:choices.append((-float(q),-1))
            if v<1:choices.append((float(q),1))
            cost,delta=min(choices,key=lambda z:z[0]);edges.append((cost,i,delta))
        edges.sort(key=lambda z:(z[0],z[1]))
        for k,actual in zip(KS,proposals):
            target=base.copy()
            for cost,i,delta in edges[:k]:
                if cost<0:target[i]+=delta
            assert np.array_equal(target,actual.cpu().numpy())
        # Actual changed candidates must match ordinary FP32 full forward CE.
        candidate_error=0.
        for ev,targets in [(select,proposals),(guard,torch.stack([c[OFF[l]:OFF[l+1]],proposals[-1]]))]:
            ls=ev.losses(c,s,np.arange(OFF[l],OFF[l+1]),targets.cpu().numpy(),x,y,np.tile(np.arange(batch),(ev.p,1)))
            refs=[]
            for target in targets:
                changed=c.clone();changed[OFF[l]:OFF[l+1]]=target
                refs.append(float(F.cross_entropy(model_forward(xx,matrices(changed,s),'relu'),yy)))
            error=float(np.max(np.abs(ls-np.array(refs))));assert error<1e-6
            candidate_error=max(candidate_error,error)
        e.reset_statistics();records.append(dict(layer=l,relative_l2=rel,candidate_ce_max_error=candidate_error))
    ref=float(F.cross_entropy(model_forward(xx,m,'relu'),yy))
    for ev in [select,guard]:
        losses=ev.losses(c,s,None,None,x,y,np.tile(np.arange(batch),(ev.p,1)));assert np.max(abs(losses-ref))<1e-6
    dump(out/'audit.json',dict(passed=True,pool_forward_reverse=True,scalar_finite_difference=records))
