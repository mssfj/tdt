from study178 import *
P,C,B,h=inventory()
print(h['available'],h['left'],h['overlap'],len(set(h['digests'])))
x,y=prepare(P[0]); X,Y=p.inputs(P[:1])
assert torch.equal(x,X[0]) and torch.equal(y,Y[0])
ids=np.array([12,22,3])
g=np.zeros(256); a=np.zeros(256)
assert decision(ids,a,g)==256
g[3]=g[12]=.1
assert decision(ids,a,g)==3
a[22]=1; g[22]=-1
assert decision(ids,a,g)==22
a[22]=-1
assert decision(ids,a,g)==3
net,ev,meta=p.parent(5000,'initial',13)
edges,vs=p.pool(net.codes[13].numpy(),13,1781000)
row=dict(edges=[e.tuple() for e in edges],receivers=vs)
t=prev.proxy(net,13,x,y,row,P[0])
b=proxy(net,13,x,y,row,P[0])
assert np.array_equal(t[0],b[0]) and np.array_equal(t[1],b[1])
f=fair(net,13,x,y,ev,edges)[0]
timed=list(operational(net,ev,13,edges,row,P[0],C[0],0,[b[0],0,0,0,f]))
assert len(timed)==17 and timed[-1].shape==(3,3,3) and net.digest()==meta['digest']
print('OK digest inventory, disjoint batches, E173 input parity, tie cases, E177 parity, operational timing, rollback')
