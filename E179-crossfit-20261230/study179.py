"""E179. Three immutable phases. Run from this directory."""
import os,sys,json,signal,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
begin=time.monotonic()
book=Path('budget.json')
phases=['submit','accept','audit']
if __name__=='__main__':
    mode=sys.argv[1]
    ledger=json.loads(book.read_bytes()) if book.exists() else {}
    left=600-sum(ledger.values())
    if list(ledger)!=phases[:phases.index(mode)] or left<2: raise RuntimeError('HOLD')
    ledger[mode]=left
    book.write_text(json.dumps(ledger))
    signal.setitimer(signal.ITIMER_REAL,left-1)
W=Path('../E177-clip-20261230')
sys.path.insert(0,str(W))
import run as prev
from run import V,H,E,p,torch,np,read,check,sha,save,pack,unpack,clock,old,cross,margin,engine
import torch.nn.functional as F
U=Path('../E178-accept-20261230')
names=['BClip','BRaw','Cross','FairS','Uniform']
units=[(s,l) for s in range(179005,179021) for l in [1,7,13]]
raw=Path('../tdt_mnist/data/MNIST/raw')
images=np.memmap(raw/'train-images-idx3-ubyte',mode='r',dtype='u1',offset=16,shape=(60000,28,28))
labels=np.memmap(raw/'train-labels-idx1-ubyte',mode='r',dtype='u1',offset=8,shape=60000)
def prepare(ids):
    x=torch.tensor(images[ids]).float().unsqueeze(1)/255
    return ((F.adaptive_avg_pool2d(x,(9,10))-.1307)/.3081).reshape(-1,90),torch.tensor(labels[ids]).long()

def inventory():
    for f,h in read(V/'freeze.json')['raw'].items(): check(sha(raw/f)==h,f)
    train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    rng=np.random.default_rng(1790000)
    bins=[[] for _ in range(10)]
    seen=set()
    def pix(i): return images[i].tobytes()
    for i in rng.permutation(train):
        k=pix(i)
        if k not in seen:
            seen.add(k)
            bins[labels[i]].append(i)
    available=list(map(len,bins))
    def batch(n,start):
        ids=[]
        for k in range(10):
            q=n//10+int((k-start)%10<n%10)
            ids.extend(bins[k][:q])
            del bins[k][:q]
        check(len(ids)==n,'capacity')
        return rng.permutation(ids)
    P,C,B=map(np.stack,zip(*[(batch(256,j),batch(256,j+6),batch(1024,j+2)) for j in range(16)]))
    ids=set(P.flat)|set(C.flat)|set(B.flat)
    check(len(ids)==len(set(map(pix,ids)))==24576 and ids<=set(train),'disjoint')
    used=set()
    audits=set()
    for f,d in read(H/'history.json')['prior'].items():
        check(sha(f)==d,f)
        a=read(f)
        for k in ['P','C','A']: used.update(a.get(k,[]))
        audits.update(a['A'])
    for f in [E/'submitted.gz',H/'choices.gz',V/'split.gz',W/'split.gz',U/'split.gz']:
        a=unpack(f)
        for k in ['P','C','A','B']:
            if k in a.files: used.update(a[k].flat)
        audits.update(a['A' if 'A' in a.files else 'B'].flat)
    overlap={}
    for key,v in [('all',used),('audit',audits)]:
        rawset=set(map(pix,v))
        overlap[key]={k:[len(v&set(x.flat)),len(rawset&set(map(pix,x.flat))),x.size] for k,x in [('X',P),('Y',C),('B',B)]}
    history=set(read(V/'history.json')['old'])
    history.update(r['parent']['digest'] for r in read(V/'rows.json'))
    history.update(read(U/'history.json')['digests'])
    digests=[p.parent(s,'initial',1)[2]['digest'] for s,l in units if l==1]
    check(len(set(digests))==16 and not set(digests)&history,'old parent')
    return P,C,B,dict(available=available,left=list(map(len,bins)),prior=sorted(history),digests=digests,overlap=overlap)

def fixed(files,output):
    save(output,dict(names=names,hashes={str(f):sha(f) for f in files}))
    print(output,sha(output))
def verify(f):
    for k,h in read(f)['hashes'].items(): check(sha(k)==h,k)
def fair(net,l,x,y,ev,edges):
    tr=net.forward(x,trace=True)
    q=p.sensitivity(net,tr,l,y,ev)
    cost=np.array([float(e.sign*q[e.v,e.u]) for e in edges])
    return cross.pick(np.zeros(256),-cost),tr['logits'],cost
clip=prev.clip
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
    return cross.pick(np.zeros(256),clip(m[ix],dm,tau)),dm,ix,tau,small,dz[:,ix],delta,tr['logits']

def decision(ids,count,gain):
    options=np.append(ids.astype(int),256)
    # prefer no change on exact tie, then lowest transition ID
    return int(options[np.lexsort((np.where(options==256,-1,options),
           -np.append(gain,0)[options],-np.append(count,0)[options]))[0]])
def table(net,edges,x,y,z,indices):
    c=(z.argmax(1)==y).to(torch.int8)
    m=margin(z,y)[0]
    d=[]; gain=[]
    for i in indices:
        a=engine.measured(net,[edges[i].tuple()],x,256)
        d.append(((a.argmax(1)==y).to(torch.int8)-c).numpy())
        gain.append((margin(a,y)[0]-m).mean())
    return np.stack(d),np.array(gain)
def operational(net,ev,l,edges,row,P,C,j,ids):
    times=np.empty((2,3,3))
    for rep in [-1,0,1]:
        for k in np.roll(np.arange(3),-rep):
            t=clock()
            x,y=prepare(P)
            ee,vs=p.pool(net.codes[l].numpy(),l,1791000+10*j)
            rr=dict(edges=[e.tuple() for e in ee],receivers=vs)
            t1=clock()
            if k==2:
                base=margin(net.forward(x),y)[0]
                _=[(margin(engine.measured(net,[e.tuple()],x,256),y)[0]-base).sum() for e in ee[:32:2]]
                if rep>=0: times[rep,k]=[clock()-t1,0,0]
                continue
            if k==0:
                pick,*_,z=proxy(net,l,x,y,rr,P)
            else:
                pick,z,_=fair(net,l,x,y,ev,ee)
            t2=clock()
            check(np.array_equal(pick,ids[0 if k==0 else 3]),'timed selection')
            if rep>=0: times[rep,k,0]=t2-t1
            for q in ([0,1] if (j+rep)%2 else [1,0]):
                u=clock()
                if q:
                    xx,yy=prepare(C)
                    zz=net.forward(xx)
                else: xx,yy,zz=x,y,z
                d,g=table(net,ee,xx,yy,zz,pick)
                count=np.zeros(256); gain=np.zeros(256)
                count[pick]=d.sum(1); gain[pick]=g
                win=decision(pick,count,gain)
                if rep>=0: times[rep,k,q+1]=t2-t+clock()-u
                yield rep,k,q,win
    yield times

def pooled(net,l,batches,row,orig,width):
    traces=[net.forward(x,trace=True) for x,_ in batches]
    def join(k,i): return {i:torch.cat([t[k][i] for t in traces])}
    tr=dict(inputs=join('inputs',l),outputs=join('outputs',l),residuals=join('residuals',(l-1)//2),version=traces[0]['version'])
    z=[t['logits'] for t in traces]
    y=torch.cat([a[1] for a in batches])
    m,_=margin(torch.cat(z),y)
    b=np.lexsort((np.concatenate(orig),abs(m)))[:width]
    tau=abs(m[b]).max()
    ix=b
    small=dict(version=tr['version'],outputs={l:tr['outputs'][l][ix]},
               residuals={(l-1)//2:tr['residuals'][(l-1)//2][ix]})
    _,v,u,s=np.array(row['edges']).T
    dz=(tr['inputs'][l][:,u].T.contiguous()*net.scales[l]*torch.tensor(s[:,None],dtype=torch.float32)).numpy()
    amp=np.abs(dz).astype(float)
    rec=row['receivers']
    group=np.array([rec.index(int(a)) for a in v])
    idx=2*group[:,None]+(dz>0)
    table=np.zeros((16,width))
    delta=np.zeros(8)
    for k,r in enumerate(rec):
        vals=amp[group==k]
        vals=vals[vals>0]
        if not len(vals): continue
        delta[k]=np.median(vals)
        for sign in (-1,1):
            val=net.inject(small,l,r,sign*float(delta[k]))
            table[2*k+int(sign>0)]=(margin(val,y[ix])[0]-m[ix])/delta[k]
    dm=table[idx[:,ix],np.arange(width)]*amp[:,ix]
    gain=clip(m[ix],dm,tau)
    return cross.pick(np.zeros(256),gain),gain,z,dict(indices=b.tolist(),tau=float(tau),delta=delta.tolist())
def submit():
    X,Y,B,h=inventory()
    save('history.json',h)
    save('split.gz',pack(X=X,Y=Y,B=B))
    rows=[]; out=[]; aux=[]; pools=[]; pg=[]
    for j,(s,l) in enumerate(units):
        net,ev,meta=p.parent(s,'initial',l)
        check(meta['digest']==h['digests'][j//3],'digest')
        edges,vs=p.pool(net.codes[l].numpy(),l,1791000+10*j)
        check(len(set(edges))==256 and len(vs)==8,'capacity')
        for a,b in zip(edges[::2],edges[1::2]):
            check((a.v,a.u)==(b.v,b.u) and a.sign==-1 and b.sign==1 and net.codes[l][a.v,a.u]==0,'legal')
        row=dict(seed=s,layer=l,parent=meta,edges=[e.tuple() for e in edges],receivers=vs)
        orig=[X[j//3],Y[j//3]]
        batches=[prepare(o) for o in orig]
        rng=np.random.default_rng(1793000+j)
        un=[2*rng.choice(128,16,replace=False)+rng.integers(2,size=16) for _ in range(1000)]
        for a,(x,y) in enumerate(batches):
            top,db,ix,t,_,_,delta=prev.proxy(net,l,x,y,row,orig[a])
            _,g,fd,tab,idx,amp,m,tie,corr=old.propose(net,l,x,y,row)
            check(np.array_equal(delta,fd) and np.all(fd>0),'delta')
            d=cross.predict(m,tie,corr,tab[idx,np.arange(256)]*amp)[0].sum(1)
            f,_,cost=fair(net,l,x,y,ev,edges)
            aux.append(np.stack([clip(m[ix],db,t),db.sum(1),g,d,cost]))
            ids=np.vstack([top,cross.pick(np.zeros(256),db.sum(1)),cross.pick(d,g),f,un])
            out.append(ids.astype('u1'))
            row['XY'[a]]=dict(indices=ix.tolist(),tau=float(t),delta=delta.tolist())
        for w in [64,128]:
            pick,score,_,info=pooled(net,l,batches,row,orig,w)
            pools.append(pick); pg.append(score); row[str(w)]=info
        rows.append(row)
        print(j,s,l,round(clock()-begin,2),flush=True)
    ids=np.stack(out).reshape(48,2,1004,16)
    pooled_ids=np.stack(pools).reshape(48,2,16)
    check(all((np.diff(np.sort(a//2,axis=-1))>0).all() for a in [ids,pooled_ids]),'distinct')
    check(np.array_equal(ids[:,0,4:],ids[:,1,4:]),'uniform')
    save('rows.json',rows)
    save('scores.gz',pack(scores=np.stack(aux).reshape(48,2,5,256),pg=np.stack(pg).reshape(48,2,256),pool=pooled_ids))
    files=[]
    for i in range(3):
        f=f'ids{i}.gz'
        save(f,pack(ids=ids[16*i:16*i+16]))
        files.append(f)
    fixed(files+['PROTOCOL.md','study179.py','history.json','rows.json','split.gz','scores.gz',
        W/'run.py',V/'run176.py',E/'study.py',old.D/'cpu.py'],'freeze.json')

def poolclock(net,l,orig,j,picks,wins):
    tm=np.empty((2,2,2))
    for rep in [-1,0,1]:
        for k in ([0,1] if (j+rep)%2 else [1,0]):
            t=clock()
            batches=[prepare(o) for o in orig]
            edges,vs=p.pool(net.codes[l].numpy(),l,1791000+10*j)
            row=dict(edges=[e.tuple() for e in edges],receivers=vs)
            t1=clock()
            pick,_,z,_=pooled(net,l,batches,row,orig,64*(k+1))
            t2=clock()
            a,g=zip(*(table(net,edges,x,y,zz,pick) for (x,y),zz in zip(batches,z)))
            count=np.zeros(256); gain=np.zeros(256)
            count[pick]=np.stack(a).sum((0,2)); gain[pick]=np.mean(g,axis=0)
            win=decision(pick,count,gain)
            elapsed=clock()-t
            check(win==wins[k] and np.array_equal(pick,picks[k]),'pool clock')
            if rep>=0: tm[k,rep]=[t2-t1,elapsed]
    return tm

def accept():
    verify('freeze.json')
    sub=unpack('split.gz')
    ids=np.concatenate([unpack(f'ids{i}.gz')['ids'] for i in range(3)])
    pools=unpack('scores.gz')['pool']
    data=[]; clocks=[]; pc=[]
    for j,row in enumerate(read('rows.json')):
        s,l=units[j]
        net,ev,meta=p.parent(s,'initial',l)
        edges,_=p.pool(net.codes[l].numpy(),l,1791000+10*j)
        check(row['parent']==meta and [list(e.tuple()) for e in edges]==row['edges'],'identity')
        orig=[sub[k][j//3] for k in 'XY']
        d=[]; gain=[]; secs=[]
        for o in orig:
            x,y=prepare(o)
            t=clock()
            a,b=table(net,edges,x,y,net.forward(x),range(256))
            secs.append(clock()-t)
            d.append(a); gain.append(b)
        counts=np.stack(d).sum(2)
        chosen=np.array([[[decision(group,counts[q],gain[q]) for group in subset] for q in range(2)] for subset in ids[j]],dtype='i2')
        check(np.array_equal(chosen[0,:,4:],chosen[1,:,4:]),'uniform')
        wins=[decision(g,counts.sum(0),np.mean(gain,axis=0)) for g in pools[j]]
        if j<24:
            for i in range(2):
                timed=list(operational(net,ev,l,edges,row,orig[i],orig[1-i],j,ids[j,i]))
                clocks.append(timed.pop())
                for rep,k,q,win in timed: check(win==chosen[i,i^q,3*k],'clock')
            pc.append(poolclock(net,l,orig,j,pools[j],wins))
        check(net.digest()==meta['digest'],'rollback')
        data.append((d,gain,chosen,wins,secs))
        print(j,s,l,round(clock()-begin,2),flush=True)
    save('decisions.gz',pack(**dict(zip(['d','gain','chosen','pool','seconds'],map(np.stack,zip(*data)))),
        times=np.stack(clocks).reshape(24,2,2,3,3),pooltimes=np.stack(pc)))
    fixed(['decisions.gz','split.gz','freeze.json','study179.py'],'lock.json')

def audit():
    verify('lock.json'); verify('freeze.json')
    X,Y=p.inputs(unpack('split.gz')['B'])
    for j,row in enumerate(read('rows.json')):
        s,l=units[j]
        net,_,meta=p.parent(s,'initial',l)
        check(row['parent']==meta,'parent')
        t=clock()
        d,ce=p.measure(net,row['edges'],X[j//3],Y[j//3])
        check(net.digest()==meta['digest'],'rollback')
        save(f'a{j:02}.gz',pack(d=d,ce=ce,sec=clock()-t))
        print(j,s,l,round(clock()-begin,2),flush=True)
if __name__=='__main__':
    try: {'submit':submit,'accept':accept,'audit':audit}[mode]()
    finally:
        ledger[mode]=clock()-begin
        save(book,ledger)
        print(ledger)
