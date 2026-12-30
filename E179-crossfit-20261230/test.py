from study179 import *
X,Y,B,h=inventory()
print(h['available'],h['left'],h['overlap'],len(set(h['digests'])))
g=np.zeros(256); a=g.copy(); ids=np.array([12,22,3])
assert decision(ids,a,g)==256
g[3]=g[12]=.1
assert decision(ids,a,g)==3
net,ev,meta=p.parent(5000,'initial',13)
edges,vs=p.pool(net.codes[13].numpy(),13,1791000)
row=dict(edges=[e.tuple() for e in edges],receivers=vs)
orig=[X[0],Y[0]]
batches=[prepare(o) for o in orig]
x,y=batches[0]
b=prev.proxy(net,13,x,y,row,X[0])
assert np.array_equal(b[0],proxy(net,13,x,y,row,X[0])[0])
f=fair(net,13,x,y,ev,edges)[0]
t=list(operational(net,ev,13,edges,row,X[0],Y[0],0,[b[0],0,0,f]))
assert t[-1].shape==(2,3,3)
picks=[]; wins=[]
for width in [64,128]:
    pick,score,z,info=pooled(net,13,batches,row,orig,width)
    m=margin(torch.cat(z),torch.cat([a[1] for a in batches]))[0]
    assert np.array_equal(info['indices'],np.lexsort((np.concatenate(orig),abs(m)))[:width])
    picks.append(pick)
    count=np.zeros(256); gain=np.zeros(256)
    for (x,y),zz in zip(batches,z):
        d,g=table(net,edges,x,y,zz,pick)
        count[pick]+=d.sum(1); gain[pick]+=g/2
    wins.append(decision(pick,count,gain))
poolclock(net,13,orig,0,picks,wins)
assert net.digest()==meta['digest']
print('OK inventory, ties, E177 parity, Pool boundaries and decisions, timing, rollback')
