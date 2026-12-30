from run176 import *
P,A,old,h=split()
print(h['distinct'])
net,ev,meta=p.parent(5000,'initial',13)
edges,vs=p.pool(net.codes[13].numpy(),13,133)
row=dict(edges=[e.tuple() for e in edges],receivers=vs)
x=torch.randn(256,90,generator=torch.Generator().manual_seed(8))
y=torch.arange(256)%10
pred,f,t=bench(net,13,x,y,row,ev,edges)
a,b,_,_,_,info=cross.propose(net,13,x,y,row,1)
assert np.array_equal(pred[0],b[0]) and np.array_equal(a,cross.pick(info[0].sum(1),pred[1]))
for q,r in zip(pred[1:4],info[1:]): assert np.array_equal(q,r)
for s,stage,l in plan:
    net,_,meta=p.parent(s,stage,l)
    assert (meta['digest'] in old)==(stage!='initial')
    edges,vs=p.pool(net.codes[l].numpy(),l,1761000+10*plan.index((s,stage,l)))
    assert len(set(edges))==256 and len(vs)==8
print('OK split, synthetic E174 equality, 42 parents/layers and pools')
