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
for i in range(3):
    ids=pool[i*256:(i+1)*256]
    for k,width in enumerate([16,8]):
        calls.clear()
        net=p.parent(5000,'initial',1)[0]
        copy=p.parent(5000,'initial',1)[0]
        r=step(net,0,i,ids,k)
        assert len(calls)==len(r['pick'])==width
        edges=r['edges']
        assert all(copy.codes[l][v,u]==0 and abs(a)==1 for l,v,u,a in edges)
        assert len(set(edges[t][:3] for t in r['pick']))==width
        if not k:
            base=r
            x,y=prepare(ids)
            assert proxy(copy,r['layer'],x,y,dict(edges=edges,receivers=r['vs']),ids)[0].tolist()==r['pick']
        else:
            for f in ['before','edges','batch','boundary','delta']: assert r[f]==base[f]
            for f in ['pick','counts','score','gain','loss','rescue']: assert r[f]==base[f][:8]
        with copy.changed([edges[r['pick'][0]]]): assert copy.digest()!=r['before']
        assert copy.digest()==r['before']
        advance(copy,r)
        print('layer',r['layer'],'measured',len(calls),'IDs',r['pick'])
print('PASS E184 3 layers, prefix parity, 16/8 counts, legality, restore, replay, no-op, tie')
