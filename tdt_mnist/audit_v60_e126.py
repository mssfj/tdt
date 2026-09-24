"""Independent exact candidate enumeration and full-forward audits."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,matrices,dump
from forward_coordinate_engine_v2 import model_forward,KS
from exact_rerank_v60 import mixed_singles,rerank_candidates

def cpu_audit():
    rng=np.random.default_rng(126901);cases=0
    for case in range(48):
        c=rng.integers(-1,2,128,dtype=np.int8);q=rng.normal(size=128).astype(np.float32)
        if case%4==0:q[:]=0
        if case%4==1:q[:]=1
        if case%4==2:q=np.round(q)
        targets,ix,ds=mixed_singles(torch.tensor(c),torch.tensor(q),rng)
        edges=[]
        for i,v in enumerate(c):
            opts=[]
            if v>-1:opts.append((-float(q[i]),-1))
            if v<1:opts.append((float(q[i]),1))
            cost,delta=min(opts,key=lambda v:v[0]);edges.append((cost,i,delta))
        edges.sort(key=lambda v:(v[0],v[1]))
        assert np.array_equal(ix[:16],[v[1] for v in edges[:16]])
        assert len(set(ix))==32 and not(set(ix[16:]) & set(v[1] for v in edges[:32]))
        for j,(i,d) in enumerate(zip(ix,ds)):
            z=c.copy();z[i]+=d;assert np.array_equal(z,targets[j+1].numpy())
            assert d==next(v[2] for v in edges if v[1]==i)
        ls=rng.normal(size=33)
        if case%3==0:ls[:]=0
        if case%3==1:ls[1:]=np.round(ls[1:])
        result,selected=rerank_candidates(torch.tensor(c),ix,ds,ls)
        expected=sorted([j for j in range(32) if ls[j+1]<ls[0]],key=lambda j:(ls[j+1],j))
        assert selected.tolist()==expected
        for k,z in zip(KS,result):
            ref=c.copy()
            for j in expected[:k]:ref[ix[j]]+=ds[j]
            assert np.array_equal(ref,z.numpy()) and np.all(np.abs(ref.astype(int)-c)<=1) and np.max(abs(ref))<=1
        cases+=1
    return dict(passed=True,cases=cases)

@torch.no_grad()
def audit_exact(engines,rerank,select,guard,c,s,x,y,batch,out):
    rng=np.random.default_rng(126902);records=[]
    for l,e in enumerate(engines):
        base=c[OFF[l]:OFF[l+1]];e.propose(c,s,x[:batch],y[:batch],rng)
        singles,ix,ds=mixed_singles(base,e.adjusted_score,rng)
        error=0.
        for start in [0,batch]:
            ids=np.arange(start,start+batch)
            ls=rerank.losses(c,s,np.arange(OFF[l],OFF[l+1]),singles.cpu().numpy(),x,y,np.tile(ids,(33,1)))
            for j,target in enumerate(singles):
                changed=c.clone();changed[OFF[l]:OFF[l+1]]=target
                ref=float(F.cross_entropy(model_forward(x[ids],matrices(changed,s),'relu'),y[ids]))
                error=max(error,abs(float(ls[j])-ref))
            nested,selected=rerank_candidates(base,ix,ds,ls)
            assert all(int((v!=base).sum())<=k for k,v in zip(KS,nested))
            for ev,targets in [(select,nested),(guard,torch.stack([base,nested[-1]]))]:
                vals=ev.losses(c,s,np.arange(OFF[l],OFF[l+1]),targets.cpu().numpy(),x,y,np.tile(ids,(ev.p,1)))
                for j,target in enumerate(targets):
                    changed=c.clone();changed[OFF[l]:OFF[l+1]]=target
                    ref=float(F.cross_entropy(model_forward(x[ids],matrices(changed,s),'relu'),y[ids]))
                    error=max(error,abs(float(vals[j])-ref))
            oracle=sorted([j for j in range(32) if ls[j+1]<ls[0]],key=lambda j:(float(ls[j+1]),j))
            assert selected.tolist()==oracle
            for k,z in zip(KS,nested):
                reference=base.cpu().numpy().copy()
                for j in oracle[:k]:reference[ix[j]]+=ds[j]
                assert np.array_equal(reference,z.cpu().numpy())
        assert error<1e-6
        records.append(dict(layer=l,max_error=error));e.reset_statistics()
    dump(out/'exact_audit.json',dict(passed=True,records=records))
