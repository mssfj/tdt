from core import *
import json,sys,hashlib,tracemalloc
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,a):
    with open(p,'x') as f:json.dump(a,f,default=lambda v:v.item(),allow_nan=False,separators=(',',':'))
arms=['P','Ppi','M','Mpi','N','F','I','Iextra']
def fixture():
    assert best(np.array([0.,-1e-14,0.]))==0
    for t in range(2):
        x,y,_=sample(t,196000)
        h=act(x[:16]);v=np.eye(8)[y[:16]] if t else y[:16]
        a=center(h)@center(h).T;b=center(v)@center(v).T
        assert abs(gram(h,y[:16])-(1-(a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b)+EPS)))<EPS
        for name in ['P','M']:
            base=train(t,196000,x,y,name,'count')
            for l in [0,1]:
                swap=train(t,196000,x,y,name,'count',swap=l+1)
                assert [r for r in base['trace'] if r[0]==l]==[r for r in swap['trace'] if r[0]==l]
            assert base['attempts']==256
        for name in arms[:7]:
            r=train(t,196000,x,y,name,'count')
            assert np.abs(r['weights']).max()<=1
            assert name=='I' or r['attempts']==256
    print('PASS invariance, ternary, counts, Gram, tolerance')
def fit(t,s,prefix):
    x,y,sat=sample(t,s)
    if prefix=='dev' and t==1:assert sat<.1
    root=f'{prefix}/{t}-{s}'
    np.savez(root+'.npz',x=x,y=y,student=weights(t,s,1),teacher=weights(t,s,0),heads=weights(t,s,6))
    data=dict(s=s,t=t,sat=sat,arms={})
    for mode in (['count'] if t>=2 else ['time','count']):
        names=arms[:5] if t>=2 else (arms if mode=='time' else arms[:-1])
        if t>=2:names=['P','Ppi','M','Mpi','I']
        for name in rng(t,s,12 if mode=='time' else 13).permutation(names):
            data['arms'][mode+'_'+name]=train(t,s,x,y,name,mode)
    if prefix=='dev' and t<2:
        for name in ('P','M'):
            goal=data['arms']['time_'+name]['changes']
            r=train(t,s,x,y,'N','match',target=goal)
            r['goal']=goal
            data['arms']['match_'+name]=r
    dump(root+'.json',data)
def metrics(t,s,x,y,arm,r):
    w=np.array(r['weights'],float)
    h=x;layers=[]
    for j in range(2):
        h=act(h@w[j].T*.5)
        z=dict(rank=np.linalg.matrix_rank(h),dead=(h==0).all(0).sum(),duplicate=8-len(np.unique(h.T,axis=0)))
        if arm[0] in 'PM':z['local']=objective(arm,h,y,weights(t,s,6)[j])
        layers.append(z)
    out=dict(loss=loss(h@w[2].T*.5,y).mean(),layers=layers)
    if arm=='F':out['native']=loss(h@np.array(r['native']).T*.5,y).mean()
    return out
def audit(prefix):
    for p in sorted(Path(prefix).glob('*.json')):
        d=json.load(open(p));t,s=d['t'],d['s']
        a=np.load(p.with_suffix('.npz'))
        q,z,_=sample(t,s,True)
        np.savez(p.with_suffix('.Q.npz'),x=q,y=z)
        heads=a['heads']
        out=dict(t=t,s=s,rank=[np.linalg.matrix_rank(h) for h in heads],zero=[(h==0).all(1).sum() for h in heads],arms={})
        for k,r in d['arms'].items():
            name=k.split('_')[1] if not k.startswith('match') else 'N'
            out['arms'][k]=[metrics(t,s,x,y,name,r) for x,y in [(a['x'],a['y']),(q,z)]]
        dump(p.with_suffix('.audit'),out)
def manifest():
    return {p.name:sha(p) for p in sorted(Path('confirm').glob('*')) if p.suffix=='.json' or (p.suffix=='.npz' and '.Q.' not in p.name)}
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='dev':
        fixture()
        Path('dev').mkdir()
        memory={}
        for t in range(4):
            for s in range(196000 if t<2 else 196200,196008 if t<2 else 196208):fit(t,s,'dev')
            if t<2:
                x,y,_=sample(t,196000)
                for name in arms:
                    tracemalloc.start()
                    train(t,196000,x,y,name,'count')
                    memory[str(t)+name]=tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
        audit('dev')
        used=cpu()
        dump('lock.json',dict(used=used,estimate=used+1.2*(8*used+200),memory=memory,scale=.5,tau=4,numpy=np.__version__))
    elif mode=='fit':
        assert json.load(open('lock.json'))['estimate']<=7200
        Path('confirm').mkdir()
        for t in range(2):
            for s in range(196100,196132):
                fit(t,s,'confirm')
                print(t,s,cpu())
        dump('frozen.json',manifest())
    elif mode=='audit':
        assert manifest()==json.load(open('frozen.json')) and len(manifest())==128
        audit('confirm')
    else:raise ValueError(mode)
    print(mode,cpu(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
