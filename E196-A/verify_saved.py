from run import *
import csv,math
def independent(x,y,w):
    for a in w[:2]:
        x=np.rint(np.maximum(0,np.einsum('ni,ji->nj',x,a)*.5)).clip(max=127)
    z=np.einsum('ni,ji->nj',x,w[2])*.5
    if y.ndim==2:return np.square(z-y).mean()
    p=np.exp(z/4)
    return -np.log(p[np.arange(len(y)),y]/p.sum(1)).mean()
def check(a,b):assert abs(a-b)<1e-10,(a,b)
assert manifest()==json.load(open('frozen.json'))
qvals={};n=0
for root in ['dev','confirm']:
    for path in sorted(Path(root).glob('*.json')):
        d=json.load(open(path));s,t=d['s'],d['t']
        a=json.load(open(path.with_suffix('.audit')))
        f=np.load(path.with_suffix('.npz'));q=np.load(path.with_suffix('.Q.npz'))
        x,y=f['x'],f['y']
        assert np.array_equal(f['student'],weights(t,s,1))
        for key,r in d['arms'].items():
            mode,name=key.split('_')
            if mode=='match':name='N'
            w=np.array(r['weights'])
            assert np.isin(w,[-1,0,1]).all()
            replay=train(t,s,x,y,name,mode,replay=r,target=r.get('goal'))
            for field in ['weights','native','trace','steps','changes','attempts','guards','read','rc']:assert json.loads(json.dumps(replay[field]))==r[field],(path,key,field)
            for split,pack in enumerate([f,q]):
                z=independent(pack['x'],pack['y'],w)
                check(z,a['arms'][key][split]['loss'])
                if name=='F':
                    b=w.copy();b[2]=r['native']
                    check(independent(pack['x'],pack['y'],b),a['arms'][key][split]['native'])
            qvals[t,s,key]=z;n+=1
assert n==1312
for row in csv.DictReader(open('all.csv')):
    check(qvals[int(row['t']),int(row['s']),row['arm']],float(row['Q']))
idx=np.random.default_rng(19699).choice(32,(100000,32))
gate=json.load(open('gate.json'))
tests=list(csv.DictReader(open('tests.csv')))
assert len(tests)==16
for m in 'PM':
    wins=[];fw=[];ni=[]
    for r in tests:
        if r['method']!=m:continue
        t=int(r['task'])
        def score(s,a):return qvals[t,s,'time_'+a]+1e-12
        d=np.array([math.log(score(s,r['base']))-math.log(score(s,m)) for s in range(196100,196132)])
        v=np.sort(d[idx].sum(1)/32)
        lo=v[312]+(v[313]-v[312])*.496875
        check(lo,float(r['lower']));check(d.mean(),float(r['D']))
        win=lo>0 and math.exp(-d.mean())<=.99
        if r['base']=='F':fw.append(win);ni.append(math.exp(-lo)<1.005)
        else:wins.append(win)
    assert gate[m]==dict(A=all(wins),B=all(wins) and all(ni) and any(fw))
print('PASS',n,'traces, independent A/Q, native F, all 16 bounds and gates',cpu(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
