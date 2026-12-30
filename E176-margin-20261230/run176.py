"""E176 CPU confirmation. Run in this directory."""
import sys,os,time,signal,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
start=time.monotonic()
if __name__=='__main__':
    mode=sys.argv[1]
    ledger=Path('budget.json')
    b=json.loads(ledger.read_bytes()) if ledger.exists() else {}
    remain=600-sum(b.values())
    if mode not in ('freeze','audit') or mode in b or remain<2: raise RuntimeError('HOLD')
    b[mode]=remain
    ledger.write_text(json.dumps(b))
    signal.setitimer(signal.ITIMER_REAL,remain-1)
D=Path('../E174-margin-20261230')
sys.path.insert(0,str(D))
import cpu as cross
from study import torch,np,save,read,sha,check,pack,unpack,clock
p=cross.p
margin=cross.margin
E=cross.E
H=Path('../E175-cross-20261230')
parents=[(s,'initial') for s in range(176005,176017)]+[(1,'middle'),(1,'late')]
plan=[(s,t,l) for s,t in parents for l in (1,7,13)]
arms=['Margin','Cross','FairS','MarginShuffle','Uniform']

def split():
    h=read(H/'history.json')
    old=set(h['old_parents'])|{r['parent']['digest'] for r in read(H/'rows.json')}
    prev={'E160_plan':set(),'E168':set(),'E169':set()}
    for path,d in h['prior'].items():
        check(sha(path)==d,path)
        prev[Path(path).parts[1][:4]].update(read(path)['A'])
    for label,path in [('E173',E/'submitted.gz'),('E175',H/'choices.gz')]:
        prev[label]=set(unpack(path)['A'].flat)
    train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    for s in range(3):
        for l in (1,7,13,15):
            for base in (1605000,1695000):
                prev['E160_plan'].update(train[p.cli.sample_ids(base+100*s+l,p.cli.DEFAULT)['A']])
    prev['saved']=set.union(*(v for k,v in prev.items() if k!='E160_plan'))
    prev['union']=set.union(*prev.values())
    raw=Path('../tdt_mnist/data/MNIST/raw')
    images=np.memmap(raw/'train-images-idx3-ubyte',mode='r',dtype='u1',offset=16,shape=(60000,784))
    labels=np.memmap(raw/'train-labels-idx1-ubyte',mode='r',dtype='u1',offset=8,shape=(60000,))
    def pix(i): return images[i].tobytes()
    rng=np.random.default_rng(1760000)
    seen=set()
    bins=[[] for _ in range(10)]
    for i in rng.permutation(train):
        key=pix(i)
        if key not in seen:
            seen.add(key)
            bins[labels[i]].append(i)
    def draw(n,j):
        out=[]
        for k in range(10):
            count=n//10+int((k-j)%10<n%10)
            out.extend(bins[k][:count])
            del bins[k][:count]
        return rng.permutation(out)
    P,A=map(np.stack,zip(*[(draw(256,j),draw(1024,j+6)) for j in range(len(parents))]))
    ids=set(P.flat)|set(A.flat)
    check(ids<=set(train) and len(ids)==len(set(map(pix,ids)))==17920,'split')
    overlap={}
    for k,v in prev.items():
        rawset=set(map(pix,v))
        overlap[k]={name:[len(set(arr.flat)&v),len(set(map(pix,arr.flat))&rawset),arr.size]
          for name,arr in [('P',P),('A',A),('initial_A',A[:12]),('initial_P',P[:12])]}
    return P,A,old,dict(old=sorted(old),overlap=overlap,distinct=len(ids))

def propose(net,l,x,y,row):
    t=clock()
    tr=net.forward(x,trace=True)
    z=tr['logits']
    m,tie=margin(z,y)
    correct=(z.argmax(1)==y).numpy().astype(np.int8)
    check(np.array_equal((m>0)|((m==0)&tie),correct),'parent')
    prep=clock()-t
    t=clock()
    _,v,u,s=np.array(row['edges']).T
    dz=(tr['inputs'][l][:,u].T.contiguous()*net.scales[l]*torch.tensor(s[:,None],dtype=torch.float32)).numpy()
    amp=np.abs(dz).astype(float)
    rec=row['receivers']
    group=np.array([rec.index(int(a)) for a in v])
    idx=2*group[:,None]+(dz>0)
    table=np.zeros((16,len(m)))
    delta=np.zeros(8)
    for k,r in enumerate(rec):
        vals=amp[group==k]
        vals=vals[vals>0]
        if not len(vals): continue
        delta[k]=np.median(vals)
        for sign in (-1,1):
            val=net.inject(tr,l,r,sign*float(delta[k]))
            table[2*k+int(sign>0)]=(margin(val,y)[0]-m)/delta[k]
    check(np.isfinite(table).all(),'nonfinite')
    change=table[idx,np.arange(len(m))]*amp
    g=change.sum(1)
    return cross.pick(np.zeros(len(g)),g),g,delta,table,idx,amp,m,tie,correct

def bench(net,l,x,y,row,ev,edges):
    def fair():
        tr=net.forward(x,trace=True)
        q=p.sensitivity(net,tr,l,y,ev)
        costs=np.array([float(e.sign*q[e.v,e.u]) for e in edges])
        return cross.pick(np.zeros(256),-costs),costs
    def direct():
        base=cross.margin(net.forward(x),y)[0]
        return [(cross.margin(p.audit.measured(net,[e.tuple()],x,256),y)[0]-base).sum() for e in edges[:32:2]]
    funcs=[lambda:propose(net,l,x,y,row),fair,direct]
    warm=[f() for f in funcs]
    times=np.empty((3,3))
    for rep in range(3):
        for k in np.roll(np.arange(3),-rep):
            t=clock()
            out=funcs[k]()
            times[rep,k]=clock()-t
            check(np.array_equal(out[0],warm[k][0]),'repeat')
    return warm[0],warm[1],times.tolist()

def freeze():
    P,A,old,h=split()
    X,Y=p.inputs(P)
    rows=[]; outputs=[]; predictions=[]
    for j,(s,stage,l) in enumerate(plan):
        net,ev,meta=p.parent(s,stage,l)
        check((meta['digest'] in old)==(stage!='initial'),'history')
        edges,vs=p.pool(net.codes[l].numpy(),l,1761000+10*j)
        check(len(set(edges))==256 and len(vs)==8,'pool')
        for a,b in zip(edges[::2],edges[1::2]):
            check((a.v,a.u)==(b.v,b.u) and a.sign==-1 and b.sign==1 and net.codes[l][a.v,a.u]==0,'legal')
        row=dict(seed=s,stage=stage,layer=l,parent=meta,edges=[e.tuple() for e in edges],receivers=vs)
        pred,(fair,cost),times=bench(net,l,X[j//3],Y[j//3],row,ev,edges)
        top,g,delta,table,idx,amp,m,tie,correct=pred
        d,amb=cross.predict(m,tie,correct,table[idx,np.arange(len(m))]*amp)
        second=cross.pick(d.sum(1),g)
        rng=np.random.default_rng(1764000+2*j)
        sh=[cross.pick(np.zeros(256),(table[idx,rng.permutation(len(m))]*amp).sum(1)) for _ in range(1000)]
        rng=np.random.default_rng(1764001+2*j)
        un=[2*rng.choice(128,16,replace=False)+rng.integers(2,size=16) for _ in range(1000)]
        ids=np.vstack([top,second,fair,sh,un]).astype(np.uint8)
        check(ids.shape==(2003,16) and (np.diff(np.sort(ids//2,axis=1),axis=1)>0).all(),'IDs')
        outputs.append(ids)
        predictions.append((d,g,delta,table,cost))
        check(net.digest()==meta['digest'],'rollback')
        row.update(times=times,zero=int((d==0).sum()),suffix=int(2*np.count_nonzero(delta)),amb=amb)
        rows.append(row)
        print(j,s,stage,l,meta['digest'][:10],flush=True)
    check(len(set(r['parent']['digest'] for r in rows))==14,'parents')
    files=['PROTOCOL.md','run176.py','rows.json','history.json','split.gz',D/'cpu.py',E/'study.py']
    save('split.gz',pack(P=P,A=A))
    for i in range(7):
        file=f'sub{i}.gz'
        ix=slice(6*i,6*i+6)
        save(file,pack(ids=np.stack(outputs[ix]),**dict(zip(['d','gain','delta','table','cost'],map(np.stack,zip(*predictions[ix]))))))
        files.append(file)
    save('rows.json',rows)
    save('history.json',h)
    save('freeze.json',dict(arms=arms,torch=str(torch.__version__),numpy=np.__version__,
          raw=read(p.E169/'results/env.json')['raw'],hashes={str(k):sha(k) for k in files}))
    print('frozen',sha('freeze.json'))

def audit():
    for path,h in read('freeze.json')['hashes'].items(): check(sha(path)==h,path)
    sub=unpack('split.gz')
    P,A,*_=split()
    check(np.array_equal(P,sub['P']) and np.array_equal(A,sub['A']),'split')
    x,y=p.inputs(A)
    for j,r in enumerate(read('rows.json')):
        net,_,meta=p.parent(r['seed'],r['stage'],r['layer'])
        check(meta==r['parent'],'digest')
        t=clock()
        d,ce=p.measure(net,r['edges'],x[j//3],y[j//3])
        sec=clock()-t
        check(meta['digest']==net.digest(),'rollback')
        save(f'a{j:02}.gz',pack(d=d,ce=ce,seconds=sec))
        print('complete',j,r['seed'],r['layer'],round(sec,3),flush=True)

if __name__=='__main__':
    try: {'freeze':freeze,'audit':audit}[mode]()
    finally:
        b[mode]=clock()-start
        save(ledger,b)
        print(b)
