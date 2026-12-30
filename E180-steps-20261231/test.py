from steps import *
import copy
net,_,meta=p.parent(5000,'initial',7)
x=torch.randn(256,90,generator=torch.Generator().manual_seed(8))
y=torch.arange(256)%10
ev=fresh()
tr=net.forward(x,trace=True)
ref=p.sensitivity(net,tr,7,y,ev)
g,q=sensitivity(net,tr,7,y,ev)
assert np.array_equal(q,ref)
snap=copy.deepcopy(ev)
edge=tuple(p.pool(net.codes[7].numpy(),7,123)[0][0].tuple())
a=.1*g.double(); b=.01*g.double().square()
with net.changed([edge]):
    assert net.digest()!=meta['digest']
    for i in [2,3]:
        tr=net.forward(x,trace=True)
        v,q=sensitivity(net,tr,7,y,ev)
        a=.9*a+.1*v.double(); b=.99*b+.01*v.double().square()
        calc=(a/(1-.9**i))/((b/(1-.99**i)).sqrt()+1e-8)
        assert ev['t']==i and np.allclose(calc.numpy(),q.flatten(),rtol=2e-5,atol=2e-6)
        assert torch.allclose(ev['first'].double(),a) and torch.allclose(ev['second'].double(),b)
assert net.digest()==meta['digest'] and snap['t']==1
ev=copy.deepcopy(snap)
assert ehash({7:ev})==ehash({7:snap})
net.commit([edge])
assert net.digest()!=meta['digest'] and net.codes[7][edge[1],edge[2]]!=0
net,_,_=p.parent(5000,'initial',7)
assert net.digest()==meta['digest']
assert decision(np.arange(16),np.zeros(256),np.zeros(256))==256
print('OK E173 first score parity, three evaluations vs float64, moment snapshot, network rollback and commit, no-update tie')
