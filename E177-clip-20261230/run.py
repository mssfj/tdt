"""E177 CPU confirmation. Run in this directory."""
import sys,os,time,signal,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
started=time.monotonic()
if __name__=='__main__':
    mode=sys.argv[1]
    ledger=Path('budget.json')
    b=json.loads(ledger.read_bytes()) if ledger.exists() else {}
    remain=600-sum(b.values())
    if mode not in ('freeze','audit') or mode in b or remain<2: raise RuntimeError('HOLD')
    b[mode]=remain
    ledger.write_text(json.dumps(b))
    signal.setitimer(signal.ITIMER_REAL,remain-1)
V=Path('../E176-margin-20261230')
sys.path.insert(0,str(V))
from run176 import *
import run176 as old
from study import audit as engine
rules=['BClip','BRaw','RRaw','RClip','ROwn','Margin','Cross']
names=rules+['Actual'+k for k in rules]+['FairS','Uniform']
probe=np.arange(0,64,2)

def split177():
    for f,h in read(V/'freeze.json')['hashes'].items():
        check(sha(V/f)==h,f)
    sub=unpack(V/'split.gz')
    P=sub['P']
    prior=set(P.flat)|set(sub['A'].flat)
    train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    raw=Path('../tdt_mnist/data/MNIST/raw')
    images=np.memmap(raw/'train-images-idx3-ubyte',mode='r',dtype='u1',offset=16,shape=(60000,784))
    labels=np.memmap(raw/'train-labels-idx1-ubyte',mode='r',dtype='u1',offset=8,shape=(60000,))
    def pix(i): return images[i].tobytes()
    seen=set(map(pix,prior))
    bins=[[] for _ in range(10)]
    for i in np.random.default_rng(1770000).permutation(train):
        if pix(i) not in seen:
            bins[labels[i]].append(i)
            seen.add(pix(i))
    quota=np.array([[102+int((k-j)%10<4) for k in range(10)] for j in range(14)])
    available=list(map(len,bins))
    check(np.all(quota.sum(0)<=available),'quota')
    B=np.array([[bins[k].pop(0) for k,n in enumerate(q) for _ in range(n)] for q in quota])
    ids=set(B.flat)
    check(len(ids)==14336 and not ids&prior and len(set(map(pix,ids|prior)))==32256,'unique')
    audits=set(unpack(E/'submitted.gz')['A'].flat)|set(sub['A'].flat)
    for path in read(H/'history.json')['prior']: audits.update(read(path)['A'])
    return P,B,dict(available=available,need=quota.sum(0).tolist(),overlap=[len(ids&audits),
        len(set(map(pix,ids))&set(map(pix,audits)))],initial_overlap=len(set(B[:12].flat)&audits))

def clip(m,d,t):
    return (np.clip(m+d,-t,t)-m).sum(1) if t else np.zeros(len(d))

def proxy(net,l,x,y,row,orig,random=None):
    tr=net.forward(x,trace=True)
    m,tie=margin(tr['logits'],y)
    b=np.lexsort((orig,abs(m)))[:64]
    tau=abs(m[b]).max()
    ix=b if random is None else random
    small=dict(version=tr['version'],outputs={l:tr['outputs'][l][ix]},
               residuals={(l-1)//2:tr['residuals'][(l-1)//2][ix]})
    _,v,u,s=np.array(row['edges']).T
    dz=(tr['inputs'][l][:,u].T.contiguous()*net.scales[l]*torch.tensor(s[:,None],dtype=torch.float32)).numpy()
    amp=np.abs(dz).astype(float)
    rec=row['receivers']
    group=np.array([rec.index(int(a)) for a in v])
    idx=2*group[:,None]+(dz>0)
    table=np.zeros((16,64))
    delta=np.zeros(8)
    for k,r in enumerate(rec):
        vals=amp[group==k]
        vals=vals[vals>0]
        if not len(vals): continue
        delta[k]=np.median(vals)
        for sign in (-1,1):
            val=net.inject(small,l,r,sign*float(delta[k]))
            table[2*k+int(sign>0)]=(margin(val,y[ix])[0]-m[ix])/delta[k]
    dm=table[idx[:,ix],np.arange(64)]*amp[:,ix]
    return cross.pick(np.zeros(256),clip(m[ix],dm,tau)),dm,ix,tau,small,dz[:,ix],delta

def bench(net,l,x,y,row,ev,edges,orig):
    def fair():
        tr=net.forward(x,trace=True)
        q=p.sensitivity(net,tr,l,y,ev)
        costs=np.array([float(e.sign*q[e.v,e.u]) for e in edges])
        return cross.pick(np.zeros(256),-costs),costs
    def direct():
        base=cross.margin(net.forward(x),y)[0]
        return [(cross.margin(p.audit.measured(net,[e.tuple()],x,256),y)[0]-base).sum() for e in edges[:32:2]]
    funcs=[lambda:proxy(net,l,x,y,row,orig),fair,direct]
    warm=[f() for f in funcs]
    times=np.empty((3,3))
    for rep in range(3):
        for k in np.roll(np.arange(3),-rep):
            t=clock()
            out=funcs[k]()
            times[rep,k]=clock()-t
            check(np.array_equal(out[0],warm[k][0]),'repeat')
    return warm[0],warm[1],times.tolist()


def scores(m,b,r,t,d,db,dr,count):
    return np.stack([clip(m[b],db,t),db.sum(1),dr.sum(1),clip(m[r],dr,t),
        clip(m[r],dr,max(abs(m[r]))),d.sum(1),d.sum(1)]),count.sum(1)

def select(g,c):
    return [cross.pick(c if i==6 else np.zeros(256),a) for i,a in enumerate(g)]

def unit(j,row,x,y,orig):
    s,stage,l=plan[j]
    net,ev,meta=p.parent(s,stage,l)
    check(meta==row['parent'],'parent')
    edges,_=p.pool(net.codes[l].numpy(),l,1761000+10*j)
    check([list(e.tuple()) for e in edges]==row['edges'],'pool')
    pred,(fair,cost),times=bench(net,l,x,y,row,ev,edges,orig)
    top,db,b,t,small,dz,delta=pred
    r=np.random.default_rng(1771000+j).choice(256,64,replace=False)
    _,dr,_,_,_,_,rd=proxy(net,l,x,y,row,orig,r)
    _,_,fd,table,idx,amp,m,tie,corr=old.propose(net,l,x,y,row)
    check(np.array_equal(rd,delta) and np.array_equal(fd,delta),'delta')
    full=table[idx,np.arange(256)]*amp
    dp=cross.predict(m,tie,corr,full)[0]
    G,C=scores(m,b,r,t,full,db,dr,dp)
    picks=select(G,C)
    prior=unpack(V/f'sub{j//6}.gz')['ids'][j%6]
    check(np.array_equal(top,picks[0]) and np.array_equal([*picks[5:],fair],prior[:3]),'legacy')
    def normal(i,ix):
        return engine.measured(net,[edges[i].tuple()],x[ix],len(ix))
    startp=clock()
    z=torch.stack([normal(i,np.arange(256)) for i in range(256)])
    actual=np.stack([margin(v,y)[0] for v in z])-m
    d=(z.argmax(2)==y).numpy().astype(np.int8)-corr
    ptime=clock()-startp
    ga,ca=scores(m,b,r,t,actual,actual[:,b],actual[:,r],d)
    ids=np.vstack([*picks,*select(ga,ca),fair,prior[1003:]]).astype('u1')
    check(ids.shape==(1015,16) and (np.diff(np.sort(ids//2,axis=1),axis=1)>0).all(),'sub')
    normal64=np.stack([margin(normal(i,b),y[b])[0] for i in probe])-margin(net.forward(x[b]),y[b])[0]
    inj=np.stack([margin(net.inject(small,l,edges[i].v,torch.tensor(dz[i])),y[b])[0] for i in probe])-m[b]
    check(net.digest()==meta['digest'],'rollback')
    return pack(ids=ids,times=times,ptime=ptime,b=b,r=r,t=t,m=m,tie=tie,corr=corr,delta=delta,
        db=db,dr=dr,dp=dp,d=d,G=G,C=C,ga=ga,ca=ca,actual=actual,normal64=normal64,inj=inj,cost=cost)

def freeze177():
    P,B,h=split177()
    save('split.gz',pack(P=P,B=B))
    save('history.json',h)
    X,Y=p.inputs(P)
    files=['split.gz','history.json','PROTOCOL.md','run.py',V/'run176.py',V/'freeze.json']
    for j,row in enumerate(read(V/'rows.json')):
        f=f'u{j:02}.gz'
        save(f,unit(j,row,X[j//3],Y[j//3],P[j//3]))
        files.append(f)
        print(j,plan[j],round(clock()-started,2),Path(f).stat().st_size,flush=True)
    save('freeze.json',dict(names=names,hashes={str(f):sha(f) for f in files}))
    print(sha('freeze.json'))

def audit177():
    for f,h in read('freeze.json')['hashes'].items(): check(sha(f)==h,f)
    X,Y=p.inputs(unpack('split.gz')['B'])
    for j,row in enumerate(read(V/'rows.json')):
        net,ev,meta=p.parent(*plan[j])
        check(row['parent']==meta,'parent')
        t=clock()
        d,ce=p.measure(net,row['edges'],X[j//3],Y[j//3])
        check(net.digest()==meta['digest'],'rollback')
        save(f'a{j:02}.gz',pack(d=d,ce=ce,sec=clock()-t))
        print(j,plan[j],round(clock()-started,2),flush=True)

if __name__=='__main__':
    try: {'freeze':freeze177,'audit':audit177}[mode]()
    finally:
        b[mode]=clock()-started
        save(ledger,b)
        print(b)
