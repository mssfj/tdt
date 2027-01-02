import numpy as np, torch as t, time, json,sys,hashlib,itertools,resource
from pathlib import Path
from network import Network,quant,linear_ordered,norm
t.set_grad_enabled(False)
assert __debug__ and t.get_num_threads()==1
clock=time.perf_counter
sha=lambda b:hashlib.sha256(b).hexdigest()
states=t.tensor(list(itertools.product((-1,0,1),repeat=4)),dtype=t.int8)
rho=.2
grid=[0.]+[j*i/16 for i in range(1,17) for j in (-1,1)]
methods=['stay','sens','prox','csens','cprox','exact']
def load(s,f):
    p=f'{s}-S/f{f}.pt'
    assert sha(Path(p).read_bytes())==json.load(open('hashes.json'))['pt'][p]
    a=t.load(p,weights_only=True,map_location='cpu')
    sizes=[(81,90)]+[(81,81)]*14+[(10,81)]
    n=Network([w.reshape(z) for w,z in zip(a['codes'].split([i*j for i,j in sizes]),sizes)],a['scale'])
    assert n.digest()==a['digest'] and a['meta']['s']==s
    return n,a['train']
def pick(loss,k):
    assert t.isfinite(loss).all()
    return k if loss[k]==loss.min() else int(loss.argmin())
def ce(z,y):
    return t.nn.functional.cross_entropy(z.flatten(0,-2).double(),y.repeat(z.numel()//10//len(y)),reduction='none').reshape(-1,len(y))
def unit(n,x,y,row,cols,mode,fixture=False):
    start=clock()
    tr=n.forward(x,True)
    old=n.codes[14][row,cols]
    k=int((states==old).all(1).nonzero().item())
    w=n.codes[14][row].repeat(81,1)
    w[:,cols]=states
    X=tr['inputs'][14]
    base=tr['outputs'][14]
    def tail(values):
        a=base.repeat(len(values),1)
        a[:,row]=values.flatten()
        h=tr['residuals'][-1].repeat(len(values),1)+.5*a
        return ce(linear_ordered(quant(norm(h)),n._mats[15]),y)
    shared=clock()-start
    def exhaustive():
        out=linear_ordered(X,w.float()*n.scales[14]).T
        assert t.equal(out[k],base[:,row])
        losses=tail(out)
        assert t.equal(losses[k],ce(tr['logits'],y)[0])
        if fixture:
            for i in range(81):
                c=[a.clone() for a in n.codes]
                c[14][row]=w[i]
                assert t.equal(ce(Network(c,n.scales).forward(x),y)[0],losses[i])
        return losses.mean(1)
    if mode=='Q':
        q=exhaustive()
        return dict(q=q.tolist(),oracle=pick(q,k),eval_s=clock()-start)
    tic=clock()
    d=(states-old).double()@(X[:,cols].double()*n.scales[14]).T
    if fixture:
        assert t.allclose(d,linear_ordered(X,w.float()*n.scales[14]).T.double()-base[:,row],atol=2e-5)
    common=shared+clock()-tic
    times=[shared]
    choices=[k]
    scores=[]
    for prox,curved in [(0,0),(1,0),(0,1),(1,1)]:
        tic=clock()
        u=t.tensor(grid if prox else grid[:3],dtype=t.double)
        L=tail(base[:,row]+u.float()[:,None])
        g=(L[2]-L[1])/(2*u[2])
        h=(L[1]+L[2]-2*L[0])/u[2]**2
        weight=rho+h.clamp_min(0) if curved else rho
        r=u[(L+rho*u[:,None]**2/2).argmin(0)] if prox else -g/weight
        loss=((d-r)**2*weight).sum(1)
        choices.append(pick(loss,k))
        times.append(common+clock()-tic)
        scores.append(loss.tolist())
    tic=clock()
    a=exhaustive()
    choices.append(pick(a,k))
    times.append(shared+clock()-tic)
    return dict(row=row,cols=cols,old=old.tolist(),choices=choices,times=times,a=a.tolist(),scores=scores)
def test():
    z=t.tensor([-6.,0.],dtype=t.double)
    y=t.tensor([1.,0.])
    r=z*0
    for _ in range(20):
        p=(z+r).sigmoid()
        r-=(p-y+rho*r)/(p*(1-p)+rho)
    d=t.tensor([[-.5,-1],[0,0],[.5,1]])
    p=z.sigmoid()
    assert pick(((d-r)**2).sum(1),1)==2 and pick(((d-r)**2*(rho+p*(1-p))).sum(1),1)==1
    vals=(t.nn.functional.softplus(z+d)-y*(z+d)).mean(1)
    assert np.allclose(vals,[3.407382,3.347811,3.408670],atol=1e-6,rtol=0)
    assert len(states.unique(dim=0))==81 and pick(t.zeros(81),40)==40
    n,_=load(193004,50)
    x=t.randn(8,90,generator=t.Generator().manual_seed(195))
    unit(n,x,t.arange(8),7,[0,8,13,80],'A',True)
    print('PASS',vals.tolist(),n.digest(),t.__version__,np.__version__)
if __name__=='__main__' and sys.argv[1]=='test':test()

def split():
    ids=t.randperm(60000,generator=t.Generator().manual_seed(5900)).numpy()[5000:55000]
    hold=np.random.default_rng([193,0]).choice(ids,5120,replace=False)
    pool=ids[~np.isin(ids,hold)]
    safe=np.loadtxt('safe.txt',dtype=np.int64)
    assert sha(Path('safe.txt').read_bytes())==Path('safe.sha256').read_text().strip()
    perm=np.random.default_rng(195001).permutation(np.intersect1d(pool,safe))
    dev,A,Q,C=np.split(perm[:3584],[1280,1536,2560])
    assert len(set(perm[:3584]))==3584 and not np.isin(perm[:3584],hold).any()
    return sha(pool.tobytes()),dev,A,Q,C
def data(ids):
    out=[]
    for fn,head,size,h in [('images-idx3',16,784,'ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db'),('labels-idx1',8,1,'65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5')]:
        p=Path('raw/train-'+fn+'-ubyte')
        assert sha(p.read_bytes())==h
        out.append(t.from_numpy(np.memmap(p,mode='r',offset=head,dtype=np.uint8,shape=(60000,size))[ids]))
    x=t.nn.functional.adaptive_avg_pool2d(out[0].float().reshape(-1,1,28,28)/255,(9,10))
    return ((x-.1307)/.3081).flatten(1),out[1].long().flatten()
def jobs(s,f):
    rng=np.random.default_rng([195,s,f])
    for row in rng.choice(81,4,replace=False):
        yield int(row),rng.choice(81,4,replace=False).tolist()
def report(rows):
    def metrics(r):
        q=np.array(r['q'])
        c=r['choices']
        a=np.array(r['a'])
        gain=q[c[0]]-q[c]
        stay=np.array(c)==c[0]
        return np.stack([gain,a[c]-min(a),gain<0,stay,stay&(q[c[0]]>min(q)),r['times']],1)
    seeds=sorted(set(r['s'] for r in rows))
    assert len(seeds)==3 and len(rows)==36
    m=np.array([np.mean([metrics(r) for r in rows if r['s']==s],0) for s in seeds])
    avg=m.mean(0)
    gates={}
    for i in [2,4]:
        g=m[:,i,0]
        delta=g-m[:,i-1,0]
        gates[methods[i]]=bool(g.mean()>0 and delta.mean()>0 and (g>0).sum()>=2 and (delta>0).sum()>=2 and avg[i,0]/avg[i,5]>=avg[i-1,0]/avg[i-1,5])
    return dict(methods=methods,columns=['gain','regret','harm','stay','miss','seconds'],seeds=seeds,values=m.tolist(),mean=avg.tolist(),gate=gates)
def write(p,v):
    with open(p,'x') as f:json.dump(v,f,allow_nan=False)
def run(mode):
    cpu=time.process_time()
    train,dev,A,Q,C=split()
    if mode=='blind':
        n,h=load(193004,50)
        assert h==train
        for part,ids in [('A',dev[:256]),('Q',dev[256:])]:
            x,y=data(ids)
            for row,col in jobs(193004,50):unit(n,x,y,row,col,part)
        estimate=36*(time.process_time()-cpu)+600
        print('blind estimate core seconds',estimate)
        write('blind.json',dict(estimate=estimate))
        return
    assert mode in ('A','Q') and json.load(open('blind.json'))['estimate']<7200
    rows=[]
    if mode=='Q':
        b=Path('A.json').read_bytes()
        assert sha(b)==Path('A.sha256').read_text().strip()
        frozen=json.loads(b)
    x,y=data(A if mode=='A' else Q)
    for s in range(193001,193004):
        for f in [10,50,100]:
            n,h=load(s,f)
            assert h==train
            for row,col in jobs(s,f):
                r=unit(n,x,y,row,col,mode)
                if mode=='Q':
                    w=frozen[len(rows)]
                    assert (s,f,row,col)==(w['s'],w['f'],w['row'],w['cols'])
                    r.update(w)
                rows.append(dict(r,s=s,f=f))
    if mode=='Q':
        write('summary.json',report(rows))
        rows=[{k:r[k] for k in ('q','oracle','eval_s')} for r in rows]
    write(mode+'.json',rows)
    print(mode,sha(Path(mode+'.json').read_bytes()))
if __name__=='__main__':
    if sys.argv[1]!='test':run(sys.argv[1])
    print('cpu',time.process_time(),'peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
