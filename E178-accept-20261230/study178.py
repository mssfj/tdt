"""E178. Three immutable phases. Run from this directory."""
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
names=['BClip','BRaw','RClip','Cross','FairS','Uniform']
units=[(s,l) for s in range(178005,178021) for l in [1,7,13]]
raw=Path('../tdt_mnist/data/MNIST/raw')
images=np.memmap(raw/'train-images-idx3-ubyte',mode='r',dtype='u1',offset=16,shape=(60000,28,28))
labels=np.memmap(raw/'train-labels-idx1-ubyte',mode='r',dtype='u1',offset=8,shape=60000)
def prepare(ids):
    x=torch.tensor(images[ids]).float().unsqueeze(1)/255
    return ((F.adaptive_avg_pool2d(x,(9,10))-.1307)/.3081).reshape(-1,90),torch.tensor(labels[ids]).long()

def inventory():
    for f,h in read(V/'freeze.json')['raw'].items(): check(sha(raw/f)==h,f)
    train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    rng=np.random.default_rng(1780000)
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
    for f in [E/'submitted.gz',H/'choices.gz',V/'split.gz',W/'split.gz']:
        a=unpack(f)
        for k in ['P','A','B']:
            if k in a.files: used.update(a[k].flat)
        audits.update(a['A' if 'A' in a.files else 'B'].flat)
    overlap={}
    for key,v in [('all',used),('audit',audits)]:
        rawset=set(map(pix,v))
        overlap[key]={k:[len(v&set(x.flat)),len(rawset&set(map(pix,x.flat))),x.size] for k,x in [('P',P),('C',C),('B',B)]}
    history=set(read(V/'history.json')['old'])
    history.update(r['parent']['digest'] for r in read(V/'rows.json'))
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
def submit():
    P,C,B,h=inventory()
    save('history.json',h)
    save('split.gz',pack(P=P,C=C,B=B))
    rows=[]; out=[]; aux=[]
    for j,(s,l) in enumerate(units):
        net,ev,meta=p.parent(s,'initial',l)
        check(meta['digest']==h['digests'][j//3],'digest')
        edges,vs=p.pool(net.codes[l].numpy(),l,1781000+10*j)
        check(len(set(edges))==256 and len(vs)==8,'capacity')
        for a,b in zip(edges[::2],edges[1::2]):
            check((a.v,a.u)==(b.v,b.u) and a.sign==-1 and b.sign==1 and net.codes[l][a.v,a.u]==0,'legal')
        row=dict(seed=s,layer=l,parent=meta,edges=[e.tuple() for e in edges],receivers=vs)
        orig=P[j//3]
        x,y=prepare(orig)
        top,db,ix,t,_,_,delta=prev.proxy(net,l,x,y,row,orig)
        r=np.random.default_rng(1782000+j).choice(256,64,replace=False)
        random,dr,_,_,_,_,rd=prev.proxy(net,l,x,y,row,orig,r)
        _,g,fd,table,idx,amp,m,tie,corr=old.propose(net,l,x,y,row)
        check(np.array_equal(delta,rd) and np.array_equal(delta,fd) and np.all(fd>0),'delta')
        d=cross.predict(m,tie,corr,table[idx,np.arange(256)]*amp)[0]
        f,_,cost=fair(net,l,x,y,ev,edges)
        rng=np.random.default_rng(1783000+j)
        un=[2*rng.choice(128,16,replace=False)+rng.integers(2,size=16) for _ in range(1000)]
        scores=[prev.clip(m[ix],db,t),db.sum(1),prev.clip(m[r],dr,t),g,d.sum(1),cost]
        ids=np.vstack([top,cross.pick(np.zeros(256),scores[1]),random,cross.pick(d.sum(1),g),f,un])
        check(ids.shape==(1005,16) and (np.diff(np.sort(ids//2,axis=1))>0).all(),'sub')
        aux.append(np.stack(scores))
        out.append(ids.astype('u1'))
        row.update(delta=delta.tolist(),boundary=ix.tolist(),random=r.tolist(),tau=float(t))
        rows.append(row)
        print(j,s,l,round(clock()-begin,2),flush=True)
    save('rows.json',rows)
    save('scores.gz',pack(scores=np.stack(aux)))
    for i in range(3): save(f'ids{i}.gz',pack(ids=np.stack(out[16*i:16*i+16])))
    fixed(['PROTOCOL.md','study178.py','history.json','rows.json','split.gz','scores.gz','ids0.gz','ids1.gz','ids2.gz',
        W/'run.py',V/'run176.py',E/'study.py',old.D/'cpu.py'],'freeze.json')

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
    times=np.empty((3,3,3))
    for rep in [-1,0,1,2]:
        for k in np.roll(np.arange(3),-rep):
            t=clock()
            x,y=prepare(P)
            ee,vs=p.pool(net.codes[l].numpy(),l,1781000+10*j)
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
            check(np.array_equal(pick,ids[0 if k==0 else 4]),'timed selection')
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

def getids():
    return np.concatenate([unpack(f'ids{i}.gz')['ids'] for i in range(3)])
def accept():
    verify('freeze.json')
    sub=unpack('split.gz')
    P,C=sub['P'],sub['C']
    ids=getids()
    data=[]
    for j,row in enumerate(read('rows.json')):
        s,l=units[j]
        net,ev,meta=p.parent(s,'initial',l)
        edges,_=p.pool(net.codes[l].numpy(),l,1781000+10*j)
        check(row['parent']==meta and [list(e.tuple()) for e in edges]==row['edges'],'identity')
        timed=list(operational(net,ev,l,edges,row,P[j//3],C[j//3],j,ids[j]))
        tm=timed.pop()
        d=[]; gain=[]; chosen=[]; secs=[]
        for orig in [P[j//3],C[j//3]]:
            x,y=prepare(orig)
            t=clock()
            a,b=table(net,edges,x,y,net.forward(x),range(256))
            secs.append(clock()-t)
            d.append(a); gain.append(b)
            counts=a.sum(1)
            chosen.append([decision(group,counts,b) for group in ids[j]])
        for rep,k,q,win in timed: check(win==chosen[q][0 if k==0 else 4],'timed acceptance')
        check(net.digest()==meta['digest'],'rollback')
        data.append((d,gain,np.array(chosen,dtype='i2'),tm,secs))
        print(j,s,l,round(clock()-begin,2),flush=True)
    save('decisions.gz',pack(**dict(zip(['d','gain','chosen','times','seconds'],map(np.stack,zip(*data))))))
    fixed(['decisions.gz','split.gz','freeze.json','study178.py'],'lock.json')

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
