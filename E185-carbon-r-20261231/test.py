from steps import *
import steps,study179
pool,B,_=inventory()
assert B.shape==(8,1024) and len(pool)==41808
assert len(set(images[i].tobytes() for i in [*pool,*B.flat]))==50000
assert not set(pool)&set(B.flat)
print('PASS B isolated by ID and pixels')
assert choose(np.array([5,3]),np.array([0,0]),np.array([0.,0.]))==256
assert choose(np.array([5,3]),np.array([1,1]),np.array([-.5,-.5]))==3
assert choose(np.array([5,3]),np.array([0,-1]),np.array([.1,1.]))==5
assert not draw(np.ones((8,90)),1,32)[0]
calls=[]
orig=study179.engine.measured
def counted(*args,**kwargs):
    calls.append(1)
    return orig(*args,**kwargs)
study179.engine.measured=counted
import runpy
prev=runpy.run_path('../E184-top8-20261231/steps.py')
w=np.zeros((8,90),int); w[:2]=1
es,m=draw(w,1,77)
edges=[e.tuple() for e in es]
rank=unique(edges,np.zeros(len(edges)))
assert list(rank)==list(range(0,256,2))
for ids,fill in [quota(edges,rank),uniform(edges,m['vs'],0,0)]:
    assert fill==2 and len(set(ids//2))==8 and len({edges[t][1] for t in ids})==6
for i in range(3):
    ids=stream(pool,0,768)[i*256:(i+1)*256]
    for k in range(3):
        calls.clear()
        net=p.parent(seeds[0],'initial',1)[0]
        copy=p.parent(seeds[0],'initial',1)[0]
        if k==2:
            def forbidden(*a,**kw): raise AssertionError('U used proxy')
            net.inject=forbidden
            steps.response=forbidden
        r=step(net,0,i,ids,k)
        steps.response=response
        assert len(calls)==len(r['pick'])==8
        edges=r['edges']
        assert all(copy.codes[l][v,u]==0 and abs(a)==1 for l,v,u,a in edges)
        assert len(set(edges[t][:3] for t in r['pick']))==8
        if not k:
            base=r
            x,y=prepare(ids)
            es,meta=prev['draw'](copy.codes[r['layer']].numpy(),r['layer'],r['seed'])
            assert [e.tuple() for e in es]==edges
            ref=dict(edges=edges,vs=r['vs'])
            pick,z=prev['response'](copy,r['layer'],x,y,ref,ids,8)
            assert pick.tolist()==r['pick'] and r['score']==ref['score']
            assert prev['choose'](pick,np.array(r['counts']),np.array(r['gain']))==r['win']
        else:
            for f in ['before','edges','batch','vs']: assert r[f]==base[f]
            assert len({edges[t][1] for t in r['pick']})==8 and r['fill']==0
            if k==1:
                assert r['rank']==base['rank'] and len(r['rank'])==128
                assert r['pick']==sorted([next(a for a in r['rank'] if edges[a][1]==v) for v in r['vs']],key=r['rank'].index)
            else:
                assert r['suffix']==0 and 'score' not in r
                rr=np.random.default_rng([185,0,i,0])
                phys=[int(rr.choice([t for t in range(0,256,2) if edges[t][1]==v])) for v in r['vs']]
                bits=np.random.default_rng([185,0,i,1]).integers(0,2,8)
                assert r['pick']==sorted(t+int(b) for t,b in zip(phys,bits))
        with copy.changed([edges[r['pick'][0]]]): assert copy.digest()!=r['before']
        assert copy.digest()==r['before']
        advance(copy,r)
        print(names[k],r['layer'],len(calls),r['pick'],r['suffix'])
print('PASS E185 E184-parity T, Q full ordering, Q U fill, U signs and no proxy, legal K8, replay, tie')
