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
prev=runpy.run_path('../E185-carbon-r-20261231/steps.py')
w=np.zeros((8,90),int)
es,m=draw(w,1,77)
edges=[e.tuple() for e in es]
assert list(unique(edges,np.zeros(256)))==list(range(0,256,2))
for i in range(3):
    ids=stream(pool,0,768)[i*256:(i+1)*256]
    x,y=prepare(ids)
    for k,width in enumerate([8,4,8]):
        calls.clear()
        net=p.parent(seeds[0],'initial',1)[0]
        copy=p.parent(seeds[0],'initial',1)[0]
        inject=net.inject
        suffix=[]
        def counted_inject(*args,**kwargs):
            suffix.append(1)
            return inject(*args,**kwargs)
        net.inject=counted_inject
        r=step(net,0,i,ids,k)
        assert len(calls)==len(r['pick'])==width
        assert len(suffix)==r['suffix']==16
        edges=r['edges']
        assert all(copy.codes[l][v,u]==0 and abs(a)==1 for l,v,u,a in edges)
        assert len(set(edges[t][:3] for t in r['pick']))==width
        if not k:
            base=r
            orig_edges,meta=prev['draw'](copy.codes[r['layer']].numpy(),r['layer'],r['seed'])
            assert [e.tuple() for e in orig_edges]==edges
            ref=dict(edges=edges,vs=r['vs'])
            pick,z=prev['response'](copy,r['layer'],x,y,ref,ids,0)
            assert pick.tolist()==r['pick'] and r['score']==ref['score'] and r['rank']==ref['rank']
            assert prev['choose'](pick,np.array(r['counts']),np.array(r['gain']))==r['win']
        else:
            for f in ['before','edges','batch','vs','rank','delta','boundary']: assert r[f]==base[f]
            if k==1:
                for f in ('pick','gain','counts','loss','score','rescue'): assert r[f]==base[f][:4]
            else:
                chosen=set(np.random.default_rng([186,0,i,8]).choice(128,8,replace=False))
                assert r['pick']==[t for t in base['rank'] if t//2 in chosen]
                assert all(t in base['rank'] for t in r['pick'])
        with copy.changed([edges[r['pick'][0]]]): assert copy.digest()!=r['before']
        assert copy.digest()==r['before']
        advance(copy,r)
        print(names[k],r['layer'],len(calls),r['pick'],len(suffix))
print('PASS E186 T8 E185 parity, T4 prefix, S8 representatives, 16 suffix, tie, unique legal K, restore/replay')
