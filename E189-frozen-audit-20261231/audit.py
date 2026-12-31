import os,resource,sys,itertools
from collections import defaultdict
from time import process_time as cpu
resource.setrlimit(resource.RLIMIT_CPU,(28700,28701))
sys.path.insert(0,'src')
from core import *
root=Path(os.getenv('ROOT','/workspace/shared/e188-final-69089235/verified'))
files=sorted(Path('raw').glob('train-*'))
assert list(map(sha,files))==RAW
im=np.fromfile(files[0],np.uint8,offset=16).reshape(-1,28,28)
labels=np.fromfile(files[1],np.uint8,offset=8)
train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
def write(name,obj):
    Path(name+'.json').write_text(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False))
def freeze():
    plan={}
    for s in range(3):
        for k in [10,29,31,[40,107,110][s],3600]:
            r=np.random.default_rng([189,s,k])
            a,b,c=[r.permutation(x)[:2] for x in [range(1,6),range(6,10),range(10,15)]]
            for j,l in enumerate([15*(s%2),a[0],b[0],c[0],15*(1-s%2),a[1],b[1],c[1]]):
                plan[f'{s}-{k}-{j}']=[int(l),r.choice(train,4864,replace=False)]
    write('plan',plan)
    return plan
def replay(s):
    p=root/'v2'/f'tdt{s}'
    final=read(p/'final.json')
    assert sha(p/'steps.jsonl')==final['log']
    net=state(s)
    stream=Stream(train,s)
    checks={}
    for f in ['initial','best','last']:
        q=torch.load(p/(f+'.pt'),map_location='cpu',weights_only=True)
        checks[q['i']]=(f,q)
    hist=[[] for _ in range(16)]
    modes=[False]*16
    exposure=np.zeros(60000,int)
    freq=Counter()
    seen={}
    snaps={}
    proof={}
    def checkpoint(i):
        if i in checks:
            f,q=checks[i]
            assert q['digest']==net.digest() and torch.equal(q['codes'],flat(net)) and torch.equal(q['scales'],net.scales)
            assert q['last']==hist and q['edit']==modes and q['version']==net.version
            x,_=prepare(im,labels,train[:256])
            z=net.forward(x)
            assert torch.equal(z,state(s,codes=q['codes']).forward(x))
            proof[f]=[i,net.digest(),hashbuf(z.numpy().tobytes()),sha(p/(f+'.pt'))]
        if i in [7040,20416,21824,final['steps']-7040]:
            k=i//704
            snaps[s,k]=(flat(net),exposure.copy(),[unlock(int((w==0).sum()),hist[l],i,704,modes[l]) for l,w in enumerate(net.codes)])
            proof[k]=dict(digest=net.digest(),edit=modes.copy(),last=hist.copy(),effective=snaps[s,k][2],history=dict(freq),density=[float((w!=0).double().mean()) for w in net.codes])
    checkpoint(0)
    for i,line in enumerate(open(p/'steps.jsonl')):
        r=json.loads(line)
        l=r['l']
        assert i==r['i'] and l==stream.layer(i)
        zero=int((net.codes[l]==0).sum())
        if i>=21120:modes=[True]*16
        modes[l]=unlock(zero,hist[l],i,704,modes[l])
        assert modes[l]==r['edit'] and zero==r['zero']
        np.add.at(exposure,stream.batch(i),1)
        e=r['change']
        hist[l]=(hist[l]+[int(e is None)])[-200:]
        if e:
            _,v,u,t=e
            old=int(net.codes[l][v,u])
            assert old==r['old'] and e[0]==l and (modes[l] or old==0)
            freq[f'{l}/{old}>{t}']+=1
            if seen.get((l,v,u))==t:freq[f'{l}/undo']+=1
            seen[l,v,u]=old
            commit(net,e)
        checkpoint(i+1)
    assert i+1==final['steps'] and len(snaps)==4 and len(proof)==7
    write('proof'+str(s),proof)
    print('verified',s,cpu(),flush=True)
    return snaps

def metrics(z,z0,y):
    a=z.argmax(-1)==y
    b=z0.argmax(-1)==y
    return dict(d=int(a.sum()-b.sum()),wc=int((a&~b).sum()),cw=int((b&~a).sum()),
        g=float((margin(z,y).double()-margin(z0,y).double()).mean()),
        ce=float(F.cross_entropy(z.double(),y)-F.cross_entropy(z0.double(),y)))
def arms(tab,pick):
    out={}
    for a,b,c,d in itertools.product(range(2),repeat=4):
        sel=tab[b]
        accept=tab[2 if d else b]
        def key(q):
            v=sel[q]
            return (v['ce'],q) if a else (-v['d'],-v['g'],q)
        q=min(pick,key=key,default=None)
        ok=False
        if q is not None:
            v=accept[q]
            ok=v['ce']<0 if c else (v['d'],v['g'])>(0,0)
        out[f'{a}{b}{c}{d}']=[q,ok]
    return out
def block(name,snap,plan,mode=False,heavy=False):
    start=cpu()
    s,k,j=map(int,name.split('-'))
    codes,exp,modes=snap
    l,ids=plan[name]
    assert len(np.unique(ids))==4864
    net=state(s,codes=codes)
    digest=net.digest()
    edit=mode or modes[l]
    w=net.codes[l].numpy().copy()
    seed=18900000+s*100000+k*10+j
    draw=pool(w,l,edit,rng(seed,2,0))
    vs,edges,_,_=draw
    x,y=prepare(im,labels,ids)
    buf=Buffers('cpu')
    tr=net.forward(x[:256],trace=True)
    pick,score,*_=proxy(net,tr,y[:256],ids[:256],l,w,draw,buf,128) if edges else ([],np.zeros(256))
    assert len(set(tuple(edges[q][:3]) for q in pick))==len(pick)
    top=pick[:4]
    debug={}
    refnet=state(s,codes=codes)
    r=trial(refnet,x[:256],y[:256],ids[:256],l,edit,seed,0,4,buf,debug)
    assert r['pick']==top and (not edges or (edges==debug['edges'] and torch.equal(debug['base'],tr['logits'])))
    def f(batch,changes):
        with temporary(net,changes):
            return torch.cat([net.forward(z) for z in batch.split(256)])
    changes={q:[e] for q,e in enumerate(edges)}
    base=[tr['logits']]+[f(x[t:t+256],[]) for t in [256,512]]
    tab=[{} for _ in base]
    for b in range(3):
        t=b*256
        for idx,q in enumerate(top):
            z=debug['measured'][idx] if b==0 else f(x[t:t+256],changes[q])
            tab[b][q]=metrics(z,base[b],y[t:t+256])
    decisions=arms(tab,top)
    q,ok=decisions['0000']
    assert (q if ok else None)==r.get('win') and (edges[q] if ok else None)==r['change']
    assert all((v['d'],v['g'])==(d,g) for v,d,g in zip(tab[0].values(),r.get('count',[]),r.get('g',[])))
    union=sorted(set(q for q,_ in decisions.values() if q!=None))
    extra={}
    if heavy:
        zero=next((q for q in sorted(range(len(edges)),key=lambda q:(-score[q],q)) if edges[q][-1]==0 and q//2 not in [t//2 for t in top[:3]]),None)
        prefixes=[]
        for n in [1,2,4,8]:
            if len(pick)>=n:
                changes[300+n]=[edges[q] for q in pick[:n]]
                prefixes.append(300+n)
        pools=dict(top4=top,wide=pick[:8],directions=top+[q^1 for q in top],
                   zero=top if zero==None else top[:3]+[zero],nested=prefixes)
        for key,p in pools.items():
            before=cpu()
            for b in (1,2):
                t=b*256
                for q in p:
                    if q not in tab[b]:tab[b][q]=metrics(f(x[t:t+256],changes[q]),base[b],y[t:t+256])
            q,ok=(min(p,key=lambda a:(tab[1][a]['ce'],a),default=None),False)
            ok=q!=None and tab[2][q]['ce']<0
            extra[key]=dict(pool=p,q=q,ok=ok,incremental=cpu()-before)
            if q!=None and q not in union:union.append(q)
    b0=f(x[768:],[])
    D={q:metrics(f(x[768:],changes[q]),b0,y[768:]) for q in union}
    oracle={}
    if heavy:
        random=np.random.default_rng([189,seed])
        used={tuple(e[1:3]) for e in edges}
        strata=defaultdict(list)
        for v,u in np.ndindex(w.shape):
            if (v,u) not in used and (edit or w[v,u]==0):
                strata[(v in vs,int(w[v,u]))].append((v,u))
        for a in strata.values():random.shuffle(a)
        outside=[]
        while len(outside)<32 and any(strata.values()):
            for a in strata.values():
                if a and len(outside)<32:outside.append(a.pop())
        for v,u in outside:
            for t in (-1,0,1):
                if t!=w[v,u]:edges.append((l,v,u,t))
        for q,e in enumerate(edges):
            oracle[q]=metrics(f(x[768:1792],[e]),b0[:1024],y[768:1792])
    assert net.digest()==digest
    return dict(name=name,l=l,mode=edit,physical=len(pick),mask=4-len(top),digest=digest,
        exposure=exp[ids],edges=edges,old=[int(w[v,u]) for _,v,u,_ in edges],ranking=pick,
        scores=score[:2*len(pick)],ABC=tab,arms=decisions,D=D,extra=extra,oracle=oracle,
        calls=[net.meter.report()['calls'],refnet.meter.report()['calls']],seconds=cpu()-start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    plan=freeze()
    snaps={}
    for s in range(3):snaps.update(replay(s))
    def run(n,**opts):
        s,k,j=map(int,n.split('-'))
        return block(n,snaps[s,k],plan,**opts)
    names=[f'{s}-{k}-{j}' for j in range(8) for s,k in snaps]
    rows=[run(n) for n in names[:12]]
    unit=sum(r['seconds'] for r in rows)/12
    size=8 if cpu()+unit*120<28000 else 4
    limit=4 if cpu()+unit*(size*15+60*55)<28000 else 1 if cpu()+unit*(size*15+15*55)<28000 else 0
    print('pilot',unit,size,limit,cpu(),flush=True)
    write('pilot',dict(seconds=unit,size=size,heavy=limit,spent=cpu()))
    for n in names[12:12*size]:rows.append(run(n))
    write('main',rows)
    alt=[run(r['name'],mode=True) if not r['mode'] else dict(name=r['name'],same=True) for r in rows if '-29-' in r['name']]
    write('alt',alt)
    print('main',cpu(),flush=True)
    for j,n in enumerate(names[:12*limit]):
        result=run(n,heavy=True)
        assert result['arms']==rows[j]['arms']
        write('audit'+str(j),result)
        print(j,cpu(),flush=True)
    write('cost',dict(cpu=cpu(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch=torch.__version__,numpy=np.__version__))

