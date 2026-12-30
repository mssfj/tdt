"""Independent scalar replay, including a non-gating exact Uniform diagnostic."""
from report import data,read,unpack,sha,Path,np,zipfile,dump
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
    ids=np.concatenate([data(f'ids{i}.gz')['ids'] for i in range(3)]).astype(int)
    scores=data('scores.gz')['scores']
    dec=data('decisions.gz')
    rows=read('rows.json')
    for j in range(48):
        rng=np.random.default_rng(1783000+j)
        for sub in ids[j,5:]:
            assert np.array_equal(sub,rng.choice(128,16,replace=False)*2+rng.integers(2,size=16))
        clip,raw,random,gain,count,cost=scores[j]
        for k,v in enumerate([clip,raw,random,gain,-cost]):
            order=sorted(range(256),key=lambda i:(-count[i] if k==3 else 0,-v[i],i))
            distinct={}
            for i in order: distinct.setdefault(i//2,i)
            assert list(distinct.values())[:16]==ids[j,k].tolist()
        for q in range(2):
            a=dec['d'][j,q].sum(1)
            g=dec['gain'][j,q]
            for i,sub in enumerate(ids[j].tolist()):
                winner=max(sub,key=lambda t:(a[t],g[t],-t))
                if (a[winner],g[winner])<=(0,0.): winner=256
                assert dec['chosen'][j,q,i]==winner
    print('OK 48000 random draws, 240 deterministic submissions, 96480 P/C choices')
    if not Path('results.json').exists(): return
    res=read('results.json')
    met=dict(np.load('metrics.npz'))
    exact=np.zeros(3)
    with zipfile.ZipFile('audit.zip') as z:
        for j in range(48):
            raw=z.read(f'a{j:02}.gz')
            assert sha(raw)==res['sha'][str(j)]
            d=unpack(raw)['d']
            n=[int(np.count_nonzero(x==1))-int(np.count_nonzero(x==-1)) for x in d]+[0]
            peak=max(n[:256])
            for i,sub in enumerate(ids[j].tolist()):
                assert met['loss'][j,i]==peak-max(n[k] for k in sub)
                for q,key in enumerate(['P_net','C_net']):
                    assert met[key][j,i]==n[dec['chosen'][j,q,i]]
            exact[0]+=peak-best_prob(sorted(range(256),key=lambda k:-n[k]))@n[:256]
            for q in range(2):
                c=dec['d'][j,q].sum(1)
                g=dec['gain'][j,q]
                order=sorted(range(256),key=lambda k:(-c[k],-g[k],k))
                exact[q+1]+=best_prob(order)@[n[k] if (c[k],g[k])>(0,0.) else 0 for k in range(256)]
    print('OK 48 audit hashes, 48240 regrets and 96480 B single-edge net gains')
    for key,x in zip(['loss','P_net','C_net'],exact):
        mean=met[key][:,5:].sum()/1000
        assert np.isclose(mean,res['total'][key][-1])
        print(key,'MC',mean,'exact',x,'MCSE',res['uniform'][key]['mcse'])
    m=met['loss'].reshape(16,3,-1).sum(1)
    a=m.sum(0)
    t=res['ms']
    g1=(100*a[0]<=85*a[5:].mean() and a[0]<=min(a[3],a[4]) and
        sum(r[0]<=r[5:].mean() for r in m)>=11 and t[0][0]*10<=t[1][0] and t[0][0]<t[2][0])
    assert g1==(res['gate']['G1']=='PASS')
    for i,q in enumerate('PC'):
        v=met[q+'_net'].sum(0)
        ok=v[0]>0 and v[0]>v[5:].mean() and v[0]>=v[4] and t[0][i+1]<t[1][i+1]
        assert ok==(res['gate'][q]['state']=='PASS')
    print('OK G1 and both G2 decisions')
if __name__=='__main__': main()
