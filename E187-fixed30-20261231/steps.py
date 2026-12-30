import time,sys,json,signal,gzip,hashlib,os
from pathlib import Path
started=time.monotonic()
book=Path('budget.json')
Z=Path('../E179-crossfit-20261230')
sys.path.insert(0,str(Z))
from study179 import V,H,E,W,U,p,torch,np,read,check,sha,save,pack,unpack,clock,old,cross,margin,prepare,raw,images,labels,proxy,pooled,table,decision,F
stable=p.stable
A=Path('../E180-steps-20261231')
names=['T8','T4']
seeds=list(range(187005,187013))

def inventory():
    for f,h in read(V/'freeze.json')['raw'].items(): check(sha(raw/f)==h,f)
    train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    rng=np.random.default_rng(1870000)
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
    B=np.stack([batch(1024,j) for j in range(8)])
    pool=np.concatenate(bins)
    ids=set(pool)|set(B.flat)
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
    prior=Path('../E181-swap-20261231')
    a=unpack(prior/'split.gz')
    audits.update(a['B'].flat); used.update(a['B'].flat); used.update(a['D'].flat)
    for j in range(12):
        runs=json.loads(gzip.decompress((prior/f'run{j:02}.gz').read_bytes()))['runs']
        n=max(max(r['offsets'])+256 for run in runs.values() for r in run['steps'])
        used.update(np.random.default_rng([181,j,0]).permutation(a['pool'])[:n])
    prev=Path('../E182-edit-20261231')
    audits.update(unpack(prev/'split.gz')['B'].flat)
    used.update(read(prev/'history.json')['prior_ids'])
    recent=Path('../E183-accept-20261231')
    audits.update(unpack(recent/'split.gz')['B'].flat)
    last=Path('../E184-top8-20261231')
    audits.update(unpack(last/'split.gz')['B'].flat)
    latest=Path('../E185-carbon-r-20261231')
    e185=unpack(latest/'split.gz')
    audits.update(e185['B'].flat)
    assert audits==set(read(latest/'history.json')['audit_ids'])|set(e185['B'].flat)
    e186root=Path('../E186-rank-width-20261231')
    e186=unpack(e186root/'split.gz')
    audits.update(e186['B'].flat)
    assert audits==set(read(e186root/'history.json')['audit_ids'])|set(e186['B'].flat)
    used.update(audits)
    import csv
    selected=set()
    for number,root in enumerate([prev,recent,last,latest,e186root],182):
        saved=unpack(root/'split.gz')
        with open(root/'snapshots.csv') as src:
            rows=list(csv.DictReader(src))
        for seed in {int(r['seed']) for r in rows}:
            n=max(int(r['allocated']) for r in rows if int(r['seed'])==seed and int(r['short'])==0)
            selected.update(np.random.default_rng([number,seed-number*1000-5,0]).permutation(saved['pool'])[:n])
    used.update(selected)
    overlap={}
    for key,v in [('all',used),('audit',audits),('selected182_186',selected),('audit186',set(e186['B'].flat))]:
        rawset=set(map(pix,v))
        overlap[key]={k:[len(v&set(x.flat)),len(rawset&set(map(pix,x.flat))),x.size] for k,x in [('train',pool),('B',B)]}
    history=set(read(V/'history.json')['old'])
    history.update(r['parent']['digest'] for r in read(V/'rows.json'))
    history.update(read(U/'history.json')['digests'])
    history.update(read(Z/'history.json')['digests'])
    history.update(read(A/'history.json')['digests'])
    history.update(read(prior/'history.json')['digests'])
    history.update(read(prev/'history.json')['digests'])
    history.update(read(recent/'history.json')['digests'])
    history.update(read(last/'history.json')['digests'])
    history.update(read(latest/'history.json')['digests'])
    history.update(read(e186root/'history.json')['digests'])
    digests=[p.parent(s,'initial',1)[2]['digest'] for s in seeds]
    check(len(set(digests))==8 and not set(digests)&history,'old parent')
    return pool,B,dict(audit_ids=sorted(map(int,audits)),prior_ids=sorted(map(int,used)),available=available,left=list(map(len,bins)),prior=sorted(history),digests=digests,overlap=overlap)


from v7.proposals import Edge
from study179 import clip
def stream(pool,j,n):
    return np.concatenate([np.random.default_rng([187,j,c]).permutation(pool) for c in range((n+len(pool)-1)//len(pool))])
def draw(w,l,seed):
    rng=np.random.default_rng(seed)
    vs=rng.permutation(len(w))[:8].tolist()
    z=[]; nz=[]
    for v in vs:
        us=rng.permutation(w.shape[1])
        mask=w[v,us]==0
        z.append(us[mask][::-1].tolist())
        nz.append(us[~mask][::-1].tolist())
    meta=dict(vs=vs,zero=list(map(len,z)),nonzero=list(map(len,nz)),allocation=[],deficit=[])
    def take(rows,n):
        out=[]
        alloc=[0]*8
        meta['deficit'].append([max(0,n//8-len(a)) for a in rows])
        while len(out)<n and any(rows):
            for j,row in enumerate(rows):
                if row and len(out)<n:
                    out.append((vs[j],row.pop()));alloc[j]+=1
        meta['allocation'].append(alloc)
        return out
    core=take(z,112)
    core+=take(z,16)
    return [Edge(l,v,u,a) for v,u in core for a in [-1,1]],meta

def unique(edges,gain):
    best={}
    for i in np.argsort(-gain,kind='stable'):
        best.setdefault(tuple(edges[i][:3]),i)
    return np.array(list(best.values()))
def shortlist(rank,k,j,i):
    assert k in (0,1)
    return rank[:(8 if k==0 else 4)]
def response(net,l,x,y,row,orig,kpolicy,j,i):
    tr=net.forward(x,trace=True)
    m,tie=margin(tr['logits'],y)
    b=np.lexsort((orig,abs(m)))[:64]
    tau=abs(m[b]).max()
    ix=b
    small=dict(version=tr['version'],outputs={l:tr['outputs'][l][ix]},
               residuals={(l-1)//2:tr['residuals'][(l-1)//2][ix]})
    _,v,u,s=np.array(row['edges']).T
    dz=(tr['inputs'][l][:,u].T.contiguous()*net.scales[l]*torch.tensor(s[:,None],dtype=torch.float32)).numpy()
    amp=np.abs(dz).astype(float)
    rec=row['vs']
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
    gain=clip(m[ix],dm,tau)
    rank=unique(row['edges'],gain)
    pick=shortlist(rank,kpolicy,j,i)
    row.update(fill=0,suffix=int(2*np.count_nonzero(delta)),rank=rank.tolist())
    row.update(boundary=ix.tolist(),tau=float(tau),delta=delta.tolist(),score=gain[pick].tolist())
    return pick,tr['logits']

def choose(ids,d,g):
    order=np.lexsort((ids,-g,-d))
    a=order[0]
    return int(ids[a]) if (d[a],g[a])>(0,0) else 256

def step(net,j,i,xid,k):
    start=clock()
    l=[1,7,13][i%3]
    seed=18700000+10000*j+i
    w=net.codes[l].numpy()
    edges,row=draw(w,l,seed)
    a=net.digest()
    row.update(layer=l,seed=seed,edges=[e.tuple() for e in edges],before=a,after=a,win=256,reason='short',
        zeros=int((w==0).sum()),size=w.size,offset=i*256)
    x,y=prepare(xid)
    row.update(batch=hashlib.sha256(xid.tobytes()+x.numpy().tobytes()+y.numpy().tobytes()).hexdigest())
    t=clock()
    if len(edges)<256:
        row['seconds']=[t-start,0.,0.,0.]
        return row
    pick,z=response(net,l,x,y,row,xid,k,j,i)
    end=clock()
    d,g=table(net,edges,x,y,z,pick)
    counted=clock()
    n=d.sum(1); harm=(d<0).sum(1)
    win=choose(pick,n,g)
    row.update(pick=pick.tolist(),counts=n.tolist(),loss=harm.tolist(),rescue=(d>0).sum(1).tolist(),
        gain=g.tolist(),win=win,reason='reject')
    if win<256:
        edge=edges[win].tuple()
        check(int(w[edge[1],edge[2]])==0,'legal')
        row.update(change=edge,reason='positive' if n[row['pick'].index(win)]>0 else 'margin')
        net.commit([edge]);row['after']=net.digest()
        check(int(net.codes[l][edge[1],edge[2]])==edge[-1],'commit')
    row['seconds']=[t-start,end-t,counted-end,clock()-counted]
    return row
def bench(ledger,started):
    check(torch.get_num_threads()==1,'threads')
    pool,B,h=inventory()
    save('split.gz',pack(pool=pool,B=B)); save('history.json',h)
    save('B.json',dict(ids=sha('split.gz'),B=hashlib.sha256(B.tobytes()).hexdigest()))
    times=[]
    for k in range(2):
        for rep in range(2):
            net=p.parent(5000,'initial',1)[0]
            start=clock()
            for i in range(6 if rep else 3):
                step(net,0,i,pool[i*256:(i+1)*256],k)
            sec=(clock()-start)/(6 if rep else 3)
        times.append(sec)
    estimate=clock()-started+ledger['setup']+480+85+8*sum(times)
    print(h['overlap'],times,estimate,flush=True)
    save('bench.json',dict(projected=[int(30/t) for t in times],times=times,estimate=estimate,torch=str(torch.__version__),numpy=np.__version__))
    check(estimate<=600,'HOLD budget')
def path(j): return f'run{j:02}.gz'
def logs(j): return json.loads(gzip.decompress(Path(path(j)).read_bytes()))
def advance(net,r):
    check(net.digest()==r['before'],'before')
    if r['win']<256: net.commit([tuple(r['change'])])
    check(net.digest()==r['after'],'after')
def diagnostic(runs):
    cuts=[]
    for name in names:
        h=[r for r in runs[name]['steps'] if r['within']]
        wins=[i+1 for i,r in enumerate(h) if r['win']<256]
        c={'t'+str(t):sum(r['time']<=t for r in h) for t in (0,8,16,22,30)}
        c.update({'s'+str(n):n if len(h)>=n else None for n in (144,288,432)})
        c.update({'a'+str(n):wins[n-1] if len(wins)>=n else None for n in (128,256,384)})
        cuts.append(c)
    return cuts
def train():
    check(read('bench.json')['estimate']<=600 and torch.get_num_threads()==1,'preflight')
    sp=unpack('split.gz')
    pool=sp['pool']
    order=[1,0]
    check(sha('split.gz')==read('B.json')['ids'],'B lock')
    for j,s in enumerate(seeds):
        seq=stream(pool,j,1024*256)
        runs={}
        for k in order[j%2:]+order[:j%2]:
            net=p.parent(s,'initial',1)[0]
            check(net.digest()==read('history.json')['digests'][j],'initial')
            rows=[];load=os.getloadavg()
            cpu=time.process_time();start=clock()
            while True:
                i=len(rows)
                a=i*256
                if a+256>len(seq): seq=stream(pool,j,a+256)
                r=step(net,j,i,seq[a:a+256],k)
                elapsed=clock()-start
                r.update(time=elapsed,within=elapsed<=30,cpu=time.process_time()-cpu)
                rows.append(r)
                if elapsed>=30: break
            runs[names[k]]=dict(start=start,load=load,load_end=os.getloadavg(),steps=rows)
            print(j,names[k],len(rows),round(elapsed,3),round(clock()-started,2),flush=True)
        diag=diagnostic(runs)
        save(path(j),gzip.compress(json.dumps(dict(runs=runs,diag=diag),separators=(',',':'),allow_nan=False).encode(),compresslevel=1,mtime=0))
    files=['PROTOCOL.md','steps.py','test.py','setup.log','B.json','entry.py','report.py','split.gz','history.json','bench.json',Z/'study179.py',E/'study.py',Path('../tdt_mnist/v7/model.py')]+list(map(path,range(8)))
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
            cuts=doc['diag'][k]
            target=sorted(set(v for v in cuts.values() if v!=None))
            out[name+'_idx']=target
            zs=[]
            def evaluate(): return p.audit.evaluate(net,X[j],256).numpy()
            for i in range(len(rows)+1):
                if i in target: zs.append(evaluate())
                if i<len(rows): advance(net,rows[i])
            out[name]=np.stack(zs)
        save(f'logits{j:02}.gz',pack(y=Y[j].numpy(),**out))
        print(j,round(clock()-started,3),flush=True)
