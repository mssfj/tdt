from report import data,read,unpack,sha,Path,np,zipfile,dump,gates
from math import comb

def best_prob(order):
    # Condition on one signed transition. The remaining 15 edges must all
    # have worse signs selected. Count their possible signed subsets.
    one,two=0,128
    seen=set()
    denom=comb(128,16)*2**16
    ways=[0]*256
    for i in order:
        edge=i//2
        if edge in seen:
            one-=1
        else:
            two-=1
        ways[i]=sum(comb(one,k)*comb(two,15-k)*2**(15-k) for k in range(16))
        if edge not in seen:
            seen.add(edge)
            one+=1
    assert sum(ways)==denom
    return np.array([x/denom for x in ways])


def main():
    loss=np.full((16,5),1000); loss[:,0]=850
    net=np.ones((16,5)); net[:,0]=2
    t=np.array([[1,1,2],[10,3,3],[2,0,0]])
    assert gates(loss,net,net-1,32,t)['G3']=='STOP'
    assert gates(loss,net,net-1,31,t)['G1']=='PASS'
    assert gates(loss,net,net,31,t)['G2']=='STOP'
    assert gates(loss*0,net,net-1,31,t)['G1']=='HOLD'
    ids=np.concatenate([data(f'ids{i}.gz')['ids'] for i in range(3)]).astype(int)
    scores=data('scores.gz')
    de=data('decisions.gz')
    def top(g,c=None):
        order=sorted(range(256),key=lambda i:(-c[i] if c is not None else 0,-g[i],i))
        distinct={}
        for i in order: distinct.setdefault(i//2,i)
        return list(distinct.values())[:16]
    def choose(s,c,g):
        i=max(s,key=lambda k:(c[k],g[k],-k))
        return i if (c[i],g[i])>(0,0) else 256
    for j in range(48):
        rng=np.random.default_rng(1793000+j)
        for a in ids[j,0,4:]: assert np.array_equal(a,rng.choice(128,16,replace=False)*2+rng.integers(2,size=16))
        assert np.array_equal(ids[j,0,4:],ids[j,1,4:])
        c=de['d'][j].sum(2)
        g=de['gain'][j]
        for i in range(2):
            b,r,m,n,f=scores['scores'][j,i]
            assert np.array_equal(ids[j,i,:4],[top(b),top(r),top(m,n),top(-f)])
            for q in range(2):
                assert np.array_equal([choose(sub,c[q],g[q]) for sub in ids[j,i].tolist()],de['chosen'][j,i,q])
            pool=top(scores['pg'][j,i])
            assert np.array_equal(scores['pool'][j,i],pool)
            assert choose(pool,c.sum(0),g.mean(0))==de['pool'][j,i]
        assert np.array_equal(de['chosen'][j,0,:,4:],de['chosen'][j,1,:,4:])
    print('OK thresholds, 48000 shared draws, 384 deterministic plus 96 Pool submissions, 192768 plus 96 Pool decisions')
    if not Path('results.json').exists(): return
    res=read('results.json')
    met=dict(np.load('metrics.npz'))
    ex=[]
    with zipfile.ZipFile('audit.zip') as z:
        for j in range(48):
            raw=z.read(f'a{j:02}.gz')
            assert sha(raw)==res['sha'][j]
            d=unpack(raw)['d']
            n=np.append(np.count_nonzero(d>0,axis=1)-np.count_nonzero(d<0,axis=1),0)
            peak=n[:256].max()
            vals=[peak-best_prob(sorted(range(256),key=lambda k:-n[k]))@n[:256]]
            for i in range(2):
                for q in range(2):
                    w=de['chosen'][j,i,q]
                    assert np.array_equal(met['net'][j,i,q],n[w])
                    assert np.array_equal(met['loss'][j,i,q],peak-n[ids[j,i]].max(1))
                c=de['d'][j,i].sum(1); g=de['gain'][j,i]
                order=sorted(range(256),key=lambda k:(-c[k],-g[k],k))
                vals.append(best_prob(order)@[n[k] if (c[k],g[k])>(0,0.) else 0 for k in range(256)])
            assert np.array_equal(met['pool_net'][j],n[de['pool'][j]])
            assert np.array_equal(met['pool_loss'][j],peak-n[scores['pool'][j]].max(1))
            ex.append(vals)
    a,x,y=np.sum(ex,0)
    dump('exact.json',dict(per_unit=ex,loss=a,XX=x,YX=x,XY=y,YY=y,same=(x+y)/2,cross=(x+y)/2))
    print('OK all 48 audit hashes, all B gains and regrets, exact Uniform loss, X, Y and symmetric gain',a,x,y,(x+y)/2)
    for k in ['loss','net']:
        m=met[k]
        same=(m[:,0,0]+m[:,1,1])/2
        cross=(m[:,0,1]+m[:,1,0])/2
        assert np.array_equal(same[:,4:],cross[:,4:])
        for name,v in [('same',same),('cross',cross)]:
            assert np.allclose(np.r_[v[:,:4].sum(0),v[:,4:].sum()/1000],res['total'][name][k])
    print('OK cross vs same Uniform differences exactly zero')
if __name__=='__main__': main()
