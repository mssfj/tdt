from race import estimate
import inspect,itertools
from run import *
from v7.model import Network

def test():
    net=Network([torch.zeros(10,81,dtype=torch.int8)]*2,torch.ones(2))
    edges,_=pool(net,1,rng(0))
    before=net.digest()
    for e in edges:
        with net.changed([e.tuple()]):
            assert net.codes[1][e.v,e.u]==e.sign
            try:
                with net.changed([e.tuple()]): pass
            except ValueError: pass
            else: raise AssertionError
    assert net.digest()==before
    g,o=strata(np.arange(256)<3,np.zeros(256),rng(1),cfg['sizes'])
    assert sorted(o)==list(range(256)) and all(set(h)&set(o[:32]) for h in g)
    d=np.array([[1.,0,-1,1,0]])
    q=np.array([[0.,1,0,1,-1]])
    gs=[np.arange(2),np.arange(2,5)]
    vals=[estimate(d,q,gs,i) for i in itertools.product(*gs)]
    assert np.allclose(np.mean(vals),d.mean())
    assert np.allclose(np.var(vals),variance(d,q,gs,[0,2]))
    assert variance(d,d,gs,[0,2])[0]==0
    seen=[]
    def measure(ids,ix):
        seen.append((set(ids),len(ix)))
        return np.zeros((2,len(ids),len(ix)))
    stages,*_=race(np.zeros((256,256)),g,o,measure,cfg['sizes'],cfg['keep'],lambda:0)
    assert [len(s) for s,n in seen]==[256,64,32] and seen[2][0]<seen[1][0]<seen[0][0]
    assert sum(len(s)*n for s,n in seen)==17408 and stages[-1]['ids']==list(range(16))
    code=inspect.getsource(unit)
    assert code.index('=propose(')<code.index('d,ce=actual(')<code.index('tx[a]')
    assert 'oracle' not in inspect.getsource(propose) and 'ty' not in inspect.signature(propose).parameters
    print('CPU tests passed')
test()
