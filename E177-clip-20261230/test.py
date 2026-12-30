from run import *
P,B,h=split177()
print(h)
assert np.array_equal(clip(np.array([0]),np.array([[2],[-3]]),1),[1,-1])
assert not clip(np.ones(64),np.ones((256,64)),0).any()
net,ev,meta=p.parent(5000,'initial',7)
edges,vs=p.pool(net.codes[7].numpy(),7,133)
row=dict(edges=[e.tuple() for e in edges],receivers=vs)
x=torch.randn(256,90,generator=torch.Generator().manual_seed(8))
y=torch.arange(256)%10
q,f,t=bench(net,7,x,y,row,ev,edges,np.arange(256))
assert len(set(q[0]//2))==16
m=margin(net.forward(x),y)[0]
assert np.array_equal(q[2],np.argsort(abs(m),kind='stable')[:64])
assert net.digest()==meta['digest']
print('OK capacity, raw disjoint, synthetic boundary, ties, clipping, bench, rollback')
