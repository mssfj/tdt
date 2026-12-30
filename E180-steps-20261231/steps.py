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
names=['Same','Pool','Fixed','Cross','Uniform','FairS','UniformPool']
seeds=list(range(180005,180017))
def minimum(k): return 12 if k in [0,4] else 6
def inventory():
    for f,h in read(V/'freeze.json')['raw'].items(): check(sha(raw/f)==h,f)
    train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    rng=np.random.default_rng(1800000)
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
    pool=np.concatenate(bins)
    ids=set(pool)|set(B.flat)
    check(len(ids)==len(set(map(pix,ids)))==len(pool)+12288 and ids<=set(train),'disjoint')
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
    overlap={}
    for key,v in [('all',used),('audit',audits)]:
        rawset=set(map(pix,v))
        overlap[key]={k:[len(v&set(x.flat)),len(rawset&set(map(pix,x.flat))),x.size] for k,x in [('train',pool),('B',B)]}
    history=set(read(V/'history.json')['old'])
    history.update(r['parent']['digest'] for r in read(V/'rows.json'))
    history.update(read(U/'history.json')['digests'])
    history.update(read(Z/'history.json')['digests'])
    digests=[p.parent(s,'initial',1)[2]['digest'] for s in seeds]
    check(len(set(digests))==12 and not set(digests)&history,'old parent')
    return pool,B,dict(available=available,left=list(map(len,bins)),prior=sorted(history),digests=digests,overlap=overlap)

def sensitivity(net,tr,l,y,ev):
    z=tr['outputs'][l]
    eps=.01*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
    delta=torch.eye(z.shape[-1])[:,None,:]*eps
    logits=stable(net,tr,l,torch.cat([z+delta,z-delta]))
    ce=F.cross_entropy(logits.flatten(0,1),y.repeat(len(logits)),reduction='none').reshape(2,-1,len(y))
    g=(((ce[0]-ce[1])/(2*eps.T))@tr['inputs'][l]/len(y)*net.scales[l]).flatten()
    def history(k): return torch.as_tensor(ev[k]).float().expand_as(g).clone()
    a=history('first').mul_(.9).add_(g,alpha=.1)
    b=history('second').mul_(.99).addcmul_(g,g,value=.01)
    t=int(ev['t'])+1
    q=(a/(1-.9**t))/((b/(1-.99**t)).sqrt()+1e-8)
    check(torch.isfinite(q).all(),'nonfinite S')
    ev.update(first=a,second=b,t=t)
    return g,q.reshape(net.codes[l].shape).numpy()


def fresh(): return dict(first=0.,second=0.,t=0)
def ehash(ev):
    h=hashlib.sha256()
    for a in ev.values():
        h.update(str(a['t']).encode())
        for key in ['first','second']: h.update(torch.as_tensor(a[key]).numpy().tobytes())
    return h.hexdigest()
def step(net,ev,k,j,i,ids):
    layer=[1,7,13][i%3]
    seed=18000000+10000*j+i
    edges,vs=p.pool(net.codes[layer].numpy(),layer,seed)
    batch=[prepare(o) for o in ids]
    rec=dict(layer=layer,seed=seed,vs=vs,edges=[e.tuple() for e in edges],win=256,reason='short')
    if k==5:
        x,y=batch[0]
        tr=net.forward(x,trace=True)
        _,q=sensitivity(net,tr,layer,y,ev.setdefault(layer,fresh()))
        z=[tr['logits']]
    if len(edges)<256: return rec
    if k==5:
        pick=cross.pick(np.zeros(256),-np.array([float(e.sign*q[e.v,e.u]) for e in edges]))
    elif k in (4,6):
        rng=np.random.default_rng(seed+1000000)
        pick=2*rng.choice(128,16,replace=False)+rng.integers(2,size=16)
        z=[net.forward(x) for x,y in batch]
    elif k in (1,2):
        pick,_,z,info=pooled(net,layer,batch,dict(edges=rec['edges'],receivers=vs),ids,64)
        rec['info']=info
    else:
        pick,_,b,t,_,_,delta,base=proxy(net,layer,*batch[0],dict(edges=rec['edges'],receivers=vs),ids[0])
        rec['info']=dict(indices=b.tolist(),tau=float(t),delta=delta.tolist())
        if k==3:
            batch=batch[1:]
            z=[net.forward(batch[0][0])]
        else: z=[base]
    d,g=zip(*(table(net,edges,x,y,zz,pick) for (x,y),zz in zip(batch,z)))
    n=np.zeros(256); gain=n.copy()
    n[pick]=np.stack(d).sum((0,2)); gain[pick]=np.mean(g,axis=0)
    win=decision(pick,n,gain)
    rec.update(pick=pick.tolist(),counts=n[pick].tolist(),gain=gain[pick].tolist(),win=win,reason='reject')
    if win<256:
        edge=edges[win].tuple()
        check(net.codes[layer][edge[1],edge[2]]==0,'zero')
        net.commit([edge])
        rec.update(change=edge,reason='commit')
    return rec

def bench():
    check(torch.get_num_threads()==1,'threads')
    pool,B,h=inventory()
    save('split.gz',pack(pool=pool,B=B));save('history.json',h)
    ids=pool[:512].reshape(2,256)
    times=[]
    for k in range(7):
        for rep in range(2):
            net,_,meta=p.parent(5000,'initial',7)
            t=clock()
            step(net,{},k,0,1,ids[:1 if k in [0,4,5] else 2])
            sec=clock()-t
        times.append(sec)
    estimate=ledger["setup"]+clock()-started+336+12*sum(v+max(0,v*minimum(k)-4) for k,v in enumerate(times))+100
    print(h['overlap'],times,estimate,flush=True)
    save('bench.json',dict(times=times,estimate=estimate,torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads()))
    check(estimate<=600,'HOLD budget')

def stream(pool,j,n):
    return np.concatenate([np.random.default_rng([180,j,c]).permutation(pool) for c in range((n+len(pool)-1)//len(pool))])
def path(j): return f'parent{j:02}.gz'
def train():
    check(read('bench.json')['estimate']<=600 and torch.get_num_threads()==1,'preflight')
    pool=unpack('split.gz')['pool']
    order=np.random.default_rng(1809999).permutation(7).tolist()
    for j,s in enumerate(seeds):
        seq=stream(pool,j,len(pool))
        runs={}
        for k in order[j%7:]+order[:j%7]:
            net,_,meta=p.parent(s,'initial',1)
            check(net.digest()==read('history.json')['digests'][j],'initial')
            logs=[];ev={}
            width=256 if k in (0,4,5) else 512
            load=os.getloadavg()
            start=clock()
            while True:
                i=len(logs)
                offset=0 if k==2 else i*width
                if offset+width>len(seq): seq=stream(pool,j,offset+width)
                ids=seq[offset:offset+width].reshape(-1,256)
                before=net.digest(); prior=ehash(ev)
                row=step(net,ev,k,j,i,ids)
                row.update(before=before,after=net.digest(),prior=prior,state=ehash(ev),offset=offset,width=width)
                elapsed=clock()-start
                row.update(time=elapsed,within=elapsed<=4)
                logs.append(row)
                if elapsed>=4 and len(logs)>=minimum(k): break
            runs[names[k]]=dict(start=start,load=load,load_end=os.getloadavg(),steps=logs)
            print(j,names[k],len(logs),round(elapsed,3),round(clock()-started,2),flush=True)
        save(path(j),gzip.compress(json.dumps(runs,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    files=['PROTOCOL.md','steps.py','test.py','split.gz','history.json','bench.json',Z/'study179.py',E/'study.py',Path('../tdt_mnist/v7/model.py')]+list(map(path,range(12)))
    save('freeze.json',{str(f):sha(f) for f in files})
    print(sha('freeze.json'))

def logs(j): return json.loads(gzip.decompress(Path(path(j)).read_bytes()))
def audit():
    for f,v in read('freeze.json').items(): check(sha(f)==v,f)
    sp=unpack('split.gz')
    X,Y=p.inputs(sp['B'])
    pool=sp['pool']
    for j,s in enumerate(seeds):
        runs=logs(j)
        common=min(len(r['steps']) for r in runs.values())
        check(common>=6 and len(runs)==7,'complete')
        out={}
        for k,name in enumerate(names):
            a=runs[name]['steps']
            net,_,_=p.parent(s,'initial',1)
            counts=[sum(t['time']<=cut for t in a) for cut in (2,4)]
            target=sorted(set(range(common+1))|set(counts)|{minimum(k)})
            check(max(target)<=len(a),'short')
            out[name+'_idx']=target
            zs=[]
            for i in range(len(a)+1):
                if i in target: zs.append(p.audit.evaluate(net,X[j],256).numpy())
                if i==len(a): break
                r=a[i]
                check(net.digest()==r['before'],'before')
                if r['win']<256: net.commit([tuple(r['change'])])
                check(net.digest()==r['after'],'after')
            out[name]=np.stack(zs)
        save(f'b{j:02}.gz',pack(y=Y[j].numpy(),**out))
        print(j,common,round(clock()-started,3),flush=True)
if __name__=='__main__':
    try: {'bench':bench,'train':train,'audit':audit}[mode]()
    finally:
        ledger[mode]=clock()-started
        save(book,ledger)
        print(ledger)
