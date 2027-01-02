import json,csv,sys,time,resource,hashlib
from pathlib import Path
import numpy as np
import core
assert __debug__
arms='P M I Iextra N F'.split()
seeds=range(196100,196132)
def read(p):return json.load(open(p))
def write(f,rows):
    with open(f,'x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def close(a,b):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
def inputs(t,s):
    p=f'src/confirm/{t}-{s}'
    raw=read(p+'.json')
    assert (raw['t'],raw['s'])==(t,s)
    f=np.load(p+'.npz')
    teacher=core.weights(t,s,0)
    assert np.array_equal(teacher,f['teacher'])
    assert np.array_equal(core.weights(t,s,1),f['student'])
    for q in [False,True]:
        x,y,_=core.sample(t,s,q)
        a=np.load(p+'.Q.npz') if q else f
        assert np.array_equal(x,a['x']) and np.array_equal(y,a['y'])
    w={k:np.array(raw['arms']['time_'+k]['weights'],float) for k in arms}
    for mat in w.values():assert mat.shape==(3,8,8) and np.isin(mat,[-1,0,1]).all()
    return teacher,x,y,w
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def pre():
    before=time.process_time()
    frozen=read('src/frozen.json')
    assert len(frozen)==128
    for name,digest in frozen.items():assert hashlib.sha256((Path('src/confirm')/name).read_bytes()).hexdigest()==digest
    for t in [0,1]:
        teacher,x,y,w=inputs(t,196100)
        tic=time.process_time()
        for _ in range(50):
            for a in [teacher,*w.values()]:assert np.isfinite(core.forward(x,a)).all()
        print('task',t,'50x7 forward CPU',time.process_time()-tic)
    sec=time.process_time();mem=rss()
    d=dict(cpu=sec,elapsed_cpu=sec-before,rss_KiB=mem,estimate=1000+256*sec,peak_KiB=262144+4*mem,numpy=np.__version__)
    print(d)
    assert d['estimate']<=14400 and d['peak_KiB']<=4194304
    with open('budget.json','x') as f:json.dump(d,f)
def exact(teacher,w):
    emb=np.random.default_rng(19616).integers(-4,5,(8,4))
    assert len(np.unique(emb,axis=0))==8
    X=emb[np.indices((8,8)).reshape(2,-1).T].reshape(64,8).astype(float)
    p=core.soft(core.forward(X,teacher)/4)
    pos=np.empty((16,64));pos[0]=1/64
    for i in range(1,16):pos[i]=(pos[i-1,:,None]*p).reshape(8,8,8).sum(0).ravel()
    close(pos.sum(1),np.ones(16))
    mu=pos.mean(0)
    marginal=mu@p
    H=-marginal@np.log(marginal)
    star=-mu@(p*np.log(p)).sum(1)
    J=H-star
    L={a:-mu@(p*np.log(core.soft(core.forward(X,m)/4))).sum(1) for a,m in w.items()}
    assert min(L.values())>=star-1e-10 and J>=-1e-10
    return H,star,J,L,pos,p
def score():
    b=read('budget.json')
    assert b['estimate']<=14400 and b['peak_KiB']<=4194304
    orig={(int(r['t']),int(r['s']),r['arm']):float(r['Q']) for r in csv.DictReader(open('src/all.csv')) if r['split']=='confirm'}
    checks=[];hard={};models={}
    for t in (0,1):
        for s in seeds:
            teacher,x,y,w=inputs(t,s)
            if t:models[s]=teacher,w
            else:assert np.array_equal(core.forward(x,teacher),y)
            audit=read(f'src/confirm/{t}-{s}.audit')
            for a in arms:
                r=core.loss(core.forward(x,w[a]),y).mean()
                old=orig[t,s,'time_'+a]
                close(r,old);close(r,audit['arms']['time_'+a][1]['loss'])
                checks.append(dict(task=t,seed=s,arm=a,old=old,reproduced=r,error=r-old))
                if t:hard[s,a]=r
    write('reproduction.csv',checks)
    print('PASS teacher, A/Q, 384 hard scores, max error',max(abs(r['error']) for r in checks))
    summary=[];rows=[];states=[]
    for s in seeds:
        H,star,J,L,pos,p=exact(*models[s])
        states.append(np.concatenate([pos.T,p],1))
        f=L['F']
        summary.append(dict(seed=s,H=H,Lstar=star,J=J,F=f,Fexcess=f-star,A=f-star-.01*f,B1=f-star-.02,B2=J-.1,reference=J-.01*H))
        for a,l in L.items():
            rows.append(dict(seed=s,arm=a,L=l,excess=l-star,ratioF=l/f,deltaF=l-f,recovery=(H-l)/J if J>0 else None,hard=hard[s,a],hardMinusSoft=hard[s,a]-l))
    write('seeds.csv',summary);write('arms.csv',rows)
    np.save('states.npy',states)
    idx=np.random.default_rng(19701).integers(32,size=(100000,32))
    intervals=[]
    for a in ['teacher',*arms]:
        items=summary if a=='teacher' else [r for r in rows if r['arm']==a]
        for k in items[0]:
            if k in ('seed','arm'):continue
            v=np.array([r[k] for r in items],float)
            assert np.isfinite(v).any()
            lo,hi=np.nanquantile(np.nanmean(v[idx],axis=1),[.025,.975])
            intervals.append(dict(arm=a,metric=k,n=np.isfinite(v).sum(),mean=np.nanmean(v),lo=lo,hi=hi))
    write('intervals.csv',intervals)
    gates=[r for r in intervals if r['metric'] in ('A','B1','B2')]
    print('STOP' if any(r['hi']<0 for r in gates) else 'CONSIDER' if all(r['lo']>0 for r in gates) else 'INCONCLUSIVE')
    print('cpu',time.process_time(),'rss_KiB',rss())
if __name__=='__main__':
    {'pre':pre,'score':score}[sys.argv[1]]()
