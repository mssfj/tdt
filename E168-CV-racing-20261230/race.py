import numpy as np
from v7.proposals import Edge

def pool(net,l,rng):
    c=net.codes[l].cpu().numpy()
    vs=rng.permutation(len(c))[:8].tolist()
    groups=[rng.permutation(np.flatnonzero(c[v]==0)).tolist() for v in vs]
    edges=[]
    while len(edges)<256:
        assert any(groups)
        for v,g in zip(vs,groups):
            if g and len(edges)<256:
                u=g.pop()
                edges.extend(Edge(l,v,u,s) for s in (-1,1))
    return edges,vs

def strata(correct,margin,rng,sizes):
    groups=[]
    for b in (False,True):
        ids=np.flatnonzero(correct==b)
        ids=ids[np.argsort(margin[ids],kind='stable')]
        groups.extend(rng.permutation(g) for g in np.split(ids,[len(ids)//2]) if len(g))
    order=[g[0] for g in groups]
    counts=np.ones(len(groups),int)
    N=np.array(list(map(len,groups)))
    while len(order)<sizes[-1]:
        j=np.argmax(np.where(counts<N,N/(counts+1),-1))
        order.append(groups[j][counts[j]])
        counts[j]+=1
    return groups,np.array(order)

def estimate(d,q,groups,ix):
    out=q.mean(1)
    for g in groups:
        s=np.intersect1d(g,ix)
        out+=len(g)/q.shape[1]*(d[:,s]-q[:,s]).mean(1)
    return out

def variance(d,q,groups,ix):
    out=np.zeros(len(d))
    for g in groups:
        N,n=len(g),len(np.intersect1d(g,ix))
        if n<N:
            out+=(N/d.shape[1])**2*(1-n/N)*(d[:,g]-q[:,g]).var(1,ddof=1)/n
    return out

def race(q,groups,order,measure,sizes,keep,clock):
    ids=np.arange(len(q))
    d=np.zeros_like(q)
    ce=np.zeros_like(q)
    prev=0
    stages=[]
    for n,k in zip(sizes,keep):
        ix=order[prev:n]
        d[np.ix_(ids,ix)],ce[np.ix_(ids,ix)]=measure(ids,ix)
        gain=estimate(d[ids],q[ids],groups,order[:n])
        aux=estimate(ce[ids],np.zeros_like(q[ids]),groups,order[:n])
        ids=ids[np.lexsort((ids,-aux,-gain))[:k]]
        stages.append(dict(ids=ids.tolist(),seconds=clock()))
        prev=n
    return stages,d,ce
