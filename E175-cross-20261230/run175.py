"""E175 CPU confirmation. Run in this directory."""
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
E=cross.E
plan=[(s,l) for s in range(175005,175009) for l in (1,7,13)]
arms=['Cross','Margin','Count','FairS','Shuffle','Uniform']

def split():
    prior=read(E/'freeze.json')
    check(sha(E/'submitted.gz')==prior['hashes']['submitted.gz'],'E173')
    check(sha(D/'cpu.py')=='f0d4f92f64e283d20287ad4facd56be0b92d9488c6b760537f77a202b9eb67a0','Cross')
    used=set()
    parents=set()
    for path,h in prior['prior'].items():
        check(sha(path)==h,path)
        f=read(path)
        parents.add(f['parent'])
        for k in ('P','C','A'): used.update(f.get(k,[]))
    for row in read(E/'units.json'): parents.add(row['meta']['digest'])
    prev=unpack(E/'submitted.gz')
    for k in ('P','A'): used.update(prev[k].flat)
    idx=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()
    train=idx[5000:55000]
    check(len(set(train)-used)==1218,'historical IDs')
    for s in range(3):
        for l in (1,7,13,15):
            for base in (1605000,1695000):
                sub=p.cli.sample_ids(base+100*s+l,p.cli.DEFAULT)
                for k in ('P','A'): used.update(train[sub[k]])
    diag=np.random.default_rng(1750000).permutation(idx[55000:])
    free=np.random.default_rng(1750001).permutation(sorted(set(train)-used))
    P=np.concatenate((free,diag[4096:]))[:1024].reshape(4,256)
    A=diag[:4096].reshape(4,1024)
    selected=set(P.flat)|set(A.flat)
    check(len(selected)==5120 and not selected.intersection(used|set(idx[:5000])),'overlap')
    return P,A,parents,dict(free_train=len(free),P_train=min(len(free),1024),
            P_diagnostic=max(0,1024-len(free)),A_diagnostic=4096,used=len(used),overlap=0,
            old_parents=sorted(parents),prior=prior['prior'])

def ties(d,g):
    c=d.sum(1)
    order=np.lexsort((np.arange(len(c)),-g,-c))
    _,first=np.unique(order//2,return_index=True)
    ids=order[np.sort(first)]
    a,b=ids[15:17]
    return dict(primary=bool(c[a]==c[b]),ID=bool(c[a]==c[b] and g[a]==g[b]),
        sign_ID=sum(int(c[i]==c[i^1] and g[i]==g[i^1]) for i in ids[:16]),
        count16=int(c[a]),count17=int(c[b]),gain16=float(g[a]),gain17=float(g[b]))

def freeze():
    P,A,old,history=split()
    x,y=p.inputs(P)
    rows=[]; outputs=[]; predictions=[]; paired=[]
    for j,(s,l) in enumerate(plan):
        net,ev,meta=p.parent(s,'initial',l)
        check(meta['digest'] not in old,'old parent')
        edges,vs=p.pool(net.codes[l].numpy(),l,1751000+10*j)
        check(len(set(edges))==256,'capacity')
        row=dict(seed=s,layer=l,parent=meta,edges=[e.tuple() for e in edges],receivers=vs)
        xx,yy=x[j//3],y[j//3]
        top,other,sh,un,stat,info=cross.propose(net,l,xx,yy,row,5000+j)
        t=clock()
        tr=net.forward(xx,trace=True)
        q=p.sensitivity(net,tr,l,yy,ev)
        costs=[float(e.sign*q[e.v,e.u]) for e in edges]
        distinct={}
        for i in np.argsort(costs,kind='stable').tolist(): distinct.setdefault(i//2,i)
        fair=list(distinct.values())[:16]
        stat['fair_seconds']=clock()-t
        ids=np.vstack([top,*other,fair,sh,un]).astype(np.uint8)
        check(ids.shape==(2004,16) and (np.diff(np.sort(ids//2,axis=1),axis=1)>0).all(),'IDs')
        outputs.append(ids)
        predictions.append(info)
        dg,raw=cross.diag(net,l,xx,yy,row['edges'],top,info[0])
        paired.append(raw)
        check(net.digest()==meta['digest'],'rollback')
        row.update(costs=costs,stats=stat,diag=dg,ties=ties(*info[:2]))
        rows.append(row)
        print(j,s,l,meta['digest'][:10],flush=True)
    check(len(set(r['parent']['digest'] for r in rows))==4,'parents')
    save('choices.gz',pack(P=P,A=A,ids=np.stack(outputs)))
    save('pred.gz',pack(**dict(zip(['d','gain','delta','table'],map(np.stack,zip(*predictions)))),p64=np.stack(paired)))
    save('rows.json',rows)
    save('history.json',history)
    save('freeze.json',dict(arms=arms,torch=str(torch.__version__),numpy=np.__version__,
          raw=read(p.E169/'results/env.json')['raw'],hashes={str(k):sha(k) for k in
          ['PROTOCOL.md','run175.py','report.py','choices.gz','pred.gz','rows.json','history.json',D/'cpu.py',E/'study.py']}))
    print('frozen',sha('choices.gz'),history['free_train'])

def audit():
    for path,h in read('freeze.json')['hashes'].items(): check(sha(path)==h,path)
    sub=unpack('choices.gz')
    P,A,*_=split()
    check(np.array_equal(P,sub['P']) and np.array_equal(A,sub['A']),'split')
    x,y=p.inputs(A)
    for j,r in enumerate(read('rows.json')):
        net,_,meta=p.parent(r['seed'],'initial',r['layer'])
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
