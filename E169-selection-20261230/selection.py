"""Proposal logic. No access to A, checkpoints, or results."""
import numpy as np

rng = np.random.default_rng

def pool(codes, layer, seed):
    from v7.proposals import Edge
    g = rng(seed+1)
    receivers = g.permutation(len(codes))[:8].tolist()
    rows = [g.permutation(np.flatnonzero(codes[v]==0)).tolist() for v in receivers]
    edges = []
    while any(rows) and len(edges)<256:
        for v, row in zip(receivers, rows):
            if row and len(edges)<256:
                u = row.pop()
                edges.extend(Edge(layer,v,u,s) for s in (-1,1))
    return edges, receivers

def generated(order, activity, seed, output):
    def fill(rest):
        return list(dict.fromkeys(order[:64]+rest))[:128]
    out = dict(s64=order[:64], s128=order[:128],
               active=fill(np.argsort(-activity,kind='stable').tolist()),
               random=fill(rng(seed+2).permutation(len(order)).tolist()))
    if output:
        out['all'] = list(range(len(order)))
    return out

def designs(z,y,seed):
    n = len(y)
    wrong = z.copy()
    wrong[np.arange(n),y] = -np.inf
    distance = abs(z[np.arange(n),y]-wrong.max(1))
    boundary = np.argsort(distance,kind='stable')[:64]
    correct = z.argmax(1)==y
    top = np.sort(z,axis=1)
    gap = top[:,-1]-top[:,-2]
    groups = []
    g = rng(seed+3)
    for b in (False,True):
        idx = np.flatnonzero(correct==b)
        idx = idx[np.argsort(gap[idx],kind='stable')]
        groups.extend(g.permutation(a) for a in np.split(idx,[len(idx)//2]) if len(a))
    N = np.array([len(a) for a in groups])
    counts = np.ones(len(groups),int)
    while counts.sum()<64:
        j = np.argmax(np.where(counts<N,N/(counts+1),-1))
        counts[j] += 1
    ix = np.concatenate([a[:m] for a,m in zip(groups,counts)])
    blocks = np.split(np.arange(64),np.cumsum(counts)[:-1])
    return dict(boundary=(boundary,np.full(64,1/64),[np.arange(64)]),
                stratified=(ix,np.repeat(N/n/counts,counts),blocks),
                P=(np.arange(n),np.full(n,1/n),[np.arange(n)]))

def bootstrap(weights,blocks,seed):
    g = rng(seed)
    draws = np.zeros((32,len(weights)))
    for block in blocks:
        for row in draws:
            np.add.at(row,g.choice(block,size=len(block)),weights[block[0]])
    return draws

def rank(d,ids,weights,blocks,mode,seed):
    """d is the common [pool, examples] signed correctness matrix."""
    ids = np.asarray(ids,dtype=int)
    x = d[ids].astype(float)
    harm = (x<0) @ weights
    if mode=='mean':
        return ids[np.lexsort((ids,harm,-(x @ weights)))[:16]].tolist()
    if mode=='J':
        gain = x @ bootstrap(weights,blocks,seed).T
        best = np.zeros(32)
    elif mode=='cover':
        open_examples = np.ones(len(weights),bool)
    else:
        raise ValueError(mode)
    taken = []
    for _ in range(min(16,len(ids))):
        score = (np.maximum(gain-best,0).mean(1) if mode=='J'
                 else (x>0) @ (weights*open_examples)-harm)
        score[taken] = -np.inf
        k = int(np.lexsort((ids,harm,-score))[0])
        taken.append(k)
        if mode=='J':
            best = np.maximum(best,gain[k])
        else:
            open_examples &= x[k]<=0
    return ids[taken].tolist()

def losses(a,subset,choice):
    if not a:
        return dict(generation=None,selection=None,miss=None)
    b = max(a[i] for i in subset)
    c = max(a[i] for i in choice)
    return dict(generation=max(a)-b,selection=b-c,miss=max(a)-c,
                first=a[choice[0]],best=c,positive=sum(a[i]>0 for i in choice))
