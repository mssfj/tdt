import time,sys,json,signal,gzip,hashlib,os
from pathlib import Path
started=time.monotonic()
book=Path('budget.json')
if __name__=='__main__':
    mode=sys.argv[1]
    phases=['setup','bench','train','audit']
    ledger=json.loads(book.read_bytes()) if book.exists() else {'setup':0}
    left=600-sum(ledger.values())
    if list(ledger)!=phases[:phases.index(mode)] or left<2: raise RuntimeError('HOLD')
    ledger[mode]=left
    book.write_text(json.dumps(ledger))
    signal.setitimer(signal.ITIMER_REAL,left-1)
Z=Path('../E179-crossfit-20261230')
sys.path.insert(0,str(Z))
from study179 import V,H,E,W,U,p,torch,np,read,check,sha,save,pack,unpack,clock,old,cross,margin,prepare,raw,images,labels,proxy,pooled,table,decision,F
stable=p.stable
A=Path('../E180-steps-20261231')
names=['Same','Cross','Swap']
seeds=list(range(181005,181017))
def minimum(k): return 48 if k==1 else 96
def inventory():
    for f,h in read(V/'freeze.json')['raw'].items(): check(sha(raw/f)==h,f)
    train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    rng=np.random.default_rng(1810000)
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
    B=np.stack([batch(1024,j) for j in range(12)])
    D=np.stack([batch(256,i) for i in range(72)]).reshape(12,3,2,256)
    pool=np.concatenate(bins)
    ids=set(D.flat)|set(pool)|set(B.flat)
    check(len(ids)==len(set(map(pix,ids)))==50000 and ids<=set(train),'disjoint')
    used=set()
    audits=set()
    for f,d in read(H/'history.json')['prior'].items():
        check(sha(f)==d,f)
        a=read(f)
        for k in ['P','C','A']: used.update(a.get(k,[]))
        audits.update(a['A'])
    for f in [E/'submitted.gz',H/'choices.gz',V/'split.gz',W/'split.gz',U/'split.gz',Z/'split.gz']:
        a=unpack(f)
        for k in ['P','C','A','B','X','Y']:
            if k in a.files: used.update(a[k].flat)
        audits.update(a['A' if 'A' in a.files else 'B'].flat)
    a=unpack(A/'split.gz')
    audits.update(a['B'].flat); used.update(a['B'].flat)
    for j in range(12):
        runs=json.loads(gzip.decompress((A/f'parent{j:02}.gz').read_bytes()))
        n=max(r['offset']+r['width'] for run in runs.values() for r in run['steps'])
        used.update(np.random.default_rng([180,j,0]).permutation(a['pool'])[:n])
    overlap={}
    for key,v in [('all',used),('audit',audits)]:
        rawset=set(map(pix,v))
        overlap[key]={k:[len(v&set(x.flat)),len(rawset&set(map(pix,x.flat))),x.size] for k,x in [('train',pool),('D',D),('B',B)]}
    history=set(read(V/'history.json')['old'])
    history.update(r['parent']['digest'] for r in read(V/'rows.json'))
    history.update(read(U/'history.json')['digests'])
    history.update(read(Z/'history.json')['digests'])
    history.update(read(A/'history.json')['digests'])
    digests=[p.parent(s,'initial',1)[2]['digest'] for s in seeds]
    check(len(set(digests))==12 and not set(digests)&history,'old parent')
    return pool,B,D,dict(available=available,left=list(map(len,bins)),prior=sorted(history),digests=digests,overlap=overlap)


def offsets(k,i):
    a=i*2 if k==1 else i
    return [256*a,256*(a if k==0 else a+1 if k==1 else a^1)]
def stream(pool,j,n):
    return np.concatenate([np.random.default_rng([181,j,c]).permutation(pool) for c in range((n+len(pool)-1)//len(pool))])
def step(net,j,i,xid,yid,same,trial=False):
    start=clock()
    l=[1,7,13][i%3]
    seed=18100000+10000*j+i+1000000*trial
    edges,vs=p.pool(net.codes[l].numpy(),l,seed)
    zc=(net.codes[l]==0)
    a=net.digest()
    row=dict(layer=l,seed=seed,vs=vs,edges=[e.tuple() for e in edges],before=a,after=a,win=256,reason='short',
        available=int(zc[vs].sum()),zeros=int(zc.sum()),size=zc.numel())
    x,y=prepare(xid)
    other=None if same else prepare(yid)
    t=clock()
    if len(edges)<256:
        check(not trial,'fork shortage')
        row['seconds']=[t-start,0.,0.]
        return row
    pick,_,b,tau,_,_,delta,z=proxy(net,l,x,y,dict(edges=row['edges'],receivers=vs),xid)
    end=clock()
    if not same:
        x,y=other
        z=net.forward(x)
    d,g=table(net,edges,x,y,z,pick)
    n=np.zeros(256); gain=n.copy()
    n[pick]=d.sum(1);gain[pick]=g
    win=decision(pick,n,gain)
    row.update(pick=pick.tolist(),counts=n[pick].tolist(),gain=g.tolist(),win=win,reason='reject',
        boundary=b.tolist(),tau=float(tau),delta=delta.tolist())
    if win<256:
        edge=edges[win].tuple()
        check(net.codes[l][edge[1],edge[2]]==0,'legal')
        if trial:
            with net.changed([edge]): row['after']=net.digest()
            check(net.digest()==a,'restore')
        else:
            net.commit([edge]);row['after']=net.digest()
        row.update(change=edge,reason='positive' if n[win]>0 else 'margin')
    row['seconds']=[t-start,end-t,clock()-end]
    return row

def bench():
    check(torch.get_num_threads()==1,'threads')
    pool,B,D,h=inventory()
    save('split.gz',pack(pool=pool,B=B,D=D)); save('history.json',h)
    times=[]
    for k in range(3):
        for rep in range(2):
            net=p.parent(5000,'initial',1)[0]
            start=clock()
            for i in range(3):
                a,b=offsets(k,i)
                step(net,0,i,pool[a:a+256],pool[b:b+256],k==0)
            sec=(clock()-start)/3
        times.append(sec)
    estimate=clock()-started+90+12*sum(max(10,v*minimum(k))+v for k,v in enumerate(times))
    print(h['overlap'],times,estimate,flush=True)
    save('bench.json',dict(times=times,estimate=estimate,torch=str(torch.__version__),numpy=np.__version__))
    check(estimate<=600,'HOLD budget')
def path(j): return f'run{j:02}.gz'
def logs(j): return json.loads(gzip.decompress(Path(path(j)).read_bytes()))
def advance(net,r):
    check(net.digest()==r['before'],'before')
    if r['win']<256: net.commit([tuple(r['change'])])
    check(net.digest()==r['after'],'after')
def forks(net,j,i,pair):
    result={}
    for dr in ['XX','XY','YX','YY']:
        r=step(net,j,i,pair[int(dr[0]=='Y')],pair[int(dr[1]=='Y')],dr[0]==dr[1],True)
        result[dr]=r
        check(net.digest()==r['before'],'restore')
    for r in result.values(): check(r['edges']==result['XX']['edges'],'pool')
    for x in 'XY': check(result[x+'X']['pick']==result[x+'Y']['pick'],'pick')
    return result
def train():
    check(read('bench.json')['estimate']<=600 and torch.get_num_threads()==1,'preflight')
    sp=unpack('split.gz')
    pool,D=sp['pool'],sp['D']
    order=np.random.default_rng(1819999).permutation(3).tolist()
    for j,s in enumerate(seeds):
        seq=stream(pool,j,512*256)
        runs={}
        for k in order[j%3:]+order[:j%3]:
            net=p.parent(s,'initial',1)[0]
            check(net.digest()==read('history.json')['digests'][j],'initial')
            rows=[];load=os.getloadavg()
            start=clock()
            while True:
                i=len(rows)
                a,b=offsets(k,i)
                if max(a,b)+256>len(seq): seq=stream(pool,j,max(a,b)+256)
                r=step(net,j,i,seq[a:a+256],seq[b:b+256],a==b)
                elapsed=clock()-start
                r.update(time=elapsed,within=elapsed<=10,offsets=[a,b])
                rows.append(r)
                if elapsed>=10 and len(rows)>=minimum(k): break
            runs[names[k]]=dict(start=start,load=load,load_end=os.getloadavg(),steps=rows)
            print(j,names[k],len(rows),round(elapsed,3),round(clock()-started,2),flush=True)
        net=p.parent(s,'initial',1)[0]
        fork={}
        for i in range(49):
            if i%24==0: fork[str(i)]=forks(net,j,i,D[j,i//24])
            if i<48: advance(net,runs['Same']['steps'][i])
        save(path(j),gzip.compress(json.dumps(dict(runs=runs,fork=fork),separators=(',',':'),allow_nan=False).encode(),mtime=0))
    files=['PROTOCOL.md','steps.py','test.py','split.gz','history.json','bench.json',Z/'study179.py',E/'study.py',Path('../tdt_mnist/v7/model.py')]+list(map(path,range(12)))
    save('freeze.json',{str(f):sha(f) for f in files})
    print(sha('freeze.json'))

def audit():
    for f,v in read('freeze.json').items(): check(sha(f)==v,f)
    X,Y=p.inputs(unpack('split.gz')['B'])
    for j,s in enumerate(seeds):
        doc=logs(j);out={}
        for k,name in enumerate(names):
            rows=doc['runs'][name]['steps']
            net=p.parent(s,'initial',1)[0]
            target=sorted(set([0,24,48,minimum(k)]+[sum(r['time']<=t for r in rows) for t in [4,10]]))
            out[name+'_idx']=target
            zs=[]
            def evaluate(): return p.audit.evaluate(net,X[j],256).numpy()
            for i in range(len(rows)+1):
                if i in target: zs.append(evaluate())
                if name=='Same' and i in [0,24,48]:
                    for dr,r in doc['fork'][str(i)].items():
                        with net.changed([tuple(r['change'])] if r['win']<256 else []):
                            check(net.digest()==r['after'],'fork')
                            out[dr+str(i)]=evaluate()
                        check(net.digest()==r['before'],'restored')
                if i<len(rows): advance(net,rows[i])
            out[name]=np.stack(zs)
        save(f'logits{j:02}.gz',pack(y=Y[j].numpy(),**out))
        print(j,round(clock()-started,3),flush=True)
if __name__=='__main__':
    try: {'bench':bench,'train':train,'audit':audit}[mode]()
    finally:
        ledger[mode]=clock()-started
        save(book,ledger)
        print(ledger)
