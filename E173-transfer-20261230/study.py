"""E173. CPU only. Freeze and audit are separate invocations."""
import os,sys,time,signal,hashlib,json,gzip,io
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=['../E169-selection-20261230','../tdt_mnist']
clock=time.monotonic
def read(p): return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p)
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(x if isinstance(x,bytes) else (json.dumps(x,separators=(',',':'),allow_nan=False)+'\n').encode())
    tmp.replace(p)
def check(b,msg):
    if not b: raise ValueError('HOLD: '+msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pack(**kw):
    buf=io.BytesIO()
    np.savez(buf,**kw)
    return gzip.compress(buf.getvalue(),mtime=0)
def unpack(p): return np.load(io.BytesIO(gzip.decompress(Path(p).read_bytes())),allow_pickle=False)
if __name__=='__main__':
    start=clock()
    mode=sys.argv[1]
    check(mode in ('freeze','audit'),'mode')
    book=read('budget.json') if Path('budget.json').exists() else {}
    check(mode not in book and (mode=='freeze' or 'freeze' in book),'ledger')
    remain=600-sum(book.values())
    check(remain>2,'budget')
    book[mode]=remain
    save('budget.json',book)
    signal.setitimer(signal.ITIMER_REAL,remain-1)

import numpy as np
import torch
import torch.nn.functional as F
from v7 import cli,audit
from experiment_v59 import initial
from activation_quantization import encode_activation
from selection import pool
cli.configure()
E168=Path('../E168-CV-racing-20261230')
E169=Path('../E169-selection-20261230')
PLAN=[(s,t,l) for s in (1,2) for t in ('initial','middle','late') for l in (1,7,13)]
ARMS=['IDplus','IDminus','HighS','MixS','FairS','Uniform']
rng=np.random.default_rng

def split():
    used=set()
    prev={}
    for root,pattern,count in [(E168,'*/ids.json',37),(E169,'*/frozen.json',12)]:
        files=sorted((root/'results').glob(pattern))
        check(len(files)==count,'prior unit inventory')
        for p in files:
            d=read(p)
            for k in ('P','C','A'): used.update(d.get(k,[]))
            prev[str(p)]=sha(p)
    train=set(torch.randperm(60000,generator=torch.Generator().manual_seed(5900))[5000:55000].tolist())
    avail=sorted(train-used)
    check(len(avail)==21186,'eligible count')
    ix=rng(1730000).permutation(avail)
    return ix[18432:19968].reshape(6,256),ix[:18432].reshape(18,1024),prev

def inputs(ix):
    raw=Path('../tdt_mnist/data/MNIST/raw')
    files=read(E169/'results/env.json')['raw']
    for name,h in files.items(): check(sha(raw/name)==h,name)
    images=np.memmap(raw/'train-images-idx3-ubyte',mode='r',dtype='u1',offset=16,shape=(60000,28,28))
    labels=np.memmap(raw/'train-labels-idx1-ubyte',mode='r',dtype='u1',offset=8,shape=(60000,))
    x=torch.tensor(images[ix.flatten()]).float().unsqueeze(1)/255
    x=(F.adaptive_avg_pool2d(x,(9,10))-.1307)/.3081
    return x.reshape(len(ix),-1,90),torch.tensor(labels[ix]).long()

def parent(s,t,l):
    c,sc=initial(s)
    filehash=None
    if t=='initial':
        cp=dict(codes=c,scales=sc)
        ev=dict(first=0.,second=0.,t=0)
    else:
        p=Path('parents')/f's{s}-{t}.pt'
        filehash=sha(p)
        check(filehash==read(E168/'manifest.json')[p.name],'parent file')
        cp=torch.load(p,map_location='cpu',weights_only=False)
        check(cp['config']['seed']==s and torch.equal(cp['scales'],sc),'identity')
        ev=cp['evidence'][l]
    net=cli.network(cp,dict(device='cpu'))
    digest=net.digest()
    p=E168/'results'/f'{t}-{s}-{l}'/'ids.json'
    if p.exists(): check(read(p)['parent']==digest,'E168 parent')
    history=hashlib.sha256(str(int(ev['t'])).encode())
    for k in ('first','second'): history.update(torch.as_tensor(ev[k]).float().numpy().tobytes())
    return net,ev,dict(checkpoint=filehash,digest=digest,t=int(ev['t']),history=history.hexdigest(),E168_unit=p.exists())

def stable(net,tr,l,out):
    def lin(x,i):
        q,scale=encode_activation(x,'a8')
        return F.linear(q.float(),net.codes[i].float())*(scale*net.scales[i])
    def norm(x): return x/torch.sqrt(x.square().mean(-1,keepdim=True)+1e-8)
    h=tr['residuals'][(l-1)//2]+.5*lin(F.relu(out),l+1)
    for i in range(l+2,15,2):
        h=h+.5*lin(F.relu(lin(norm(h),i)),i+1)
    return lin(norm(h),15)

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
    return q.reshape(net.codes[l].shape).numpy()

def choose(edges,vs,order,ma,r):
    mix=list(dict.fromkeys(order[:64]+rng(r+2).permutation(len(order)).tolist()))[:128]
    def physical(ids):
        d={}
        for i in ids: d.setdefault(i//2,[]).append(i)
        return d
    m=physical(mix)
    keys=sorted(m)
    check(len(keys)>16,'too few')
    def fair(ids): return [v[0] for v in list(physical(ids).values())[:16]]
    times={}
    det=[]
    for name in ARMS[:5]:
        t=clock()
        if name=='IDplus': out=[max(m[k]) for k in keys[:16]]
        elif name=='IDminus': out=[min(m[k]) for k in keys[:16]]
        elif name=='FairS': out=fair(order)
        elif name=='MixS': out=fair([i for i in order if i in mix])
        else:
            rows=[sorted([k for k in keys if edges[k*2].v==v],key=lambda k:-ma[edges[2*k].u]) for v in vs]
            out=[min(m[row[j]],key=order.index) for j in range(max(map(len,rows))) for row in rows if j<len(row)][:16]
        times[name]=clock()-t
        det.append(out)
    t=clock()
    g=rng(r+3)
    random=[[int(g.choice(m[k])) for k in g.choice(keys,16,replace=False)] for _ in range(1000)]
    times['Uniform1000']=clock()-t
    ids=np.asarray(det+random,dtype=np.uint8)
    check(ids.shape==(1005,16) and (np.diff(np.sort(ids//2,axis=1),axis=1)>0).all(),'physical duplication')
    check(np.isin(np.delete(ids,4,axis=0),mix).all(),'mixed pool')
    return mix,ids,times

def freeze():
    p,a,prev=split()
    x,y=inputs(p)
    rows=[]
    draws=[]
    for j,(s,t,l) in enumerate(PLAN):
        begin=clock()
        net,ev,meta=parent(s,t,l)
        r=1731000+10*j
        edges,vs=pool(net.codes[l].numpy(),l,r)
        tr=net.forward(x[j//3],trace=True)
        ma=tr['inputs'][l].double().abs().mean(0).numpy()
        ts=clock()
        q=sensitivity(net,tr,l,y[j//3],ev)
        costs=[float(e.sign*q[e.v,e.u]) for e in edges]
        order=np.argsort(costs,kind='stable').tolist()
        end=clock()
        mix,ids,times=choose(edges,vs,order,ma,r)
        rows.append(dict(unit=[s,t,l],meta=meta,seed=r,edges=[e.tuple() for e in edges],
                         receivers=vs,mix=mix,order=order,costs=costs,ma=ma.tolist(),extra=times,
                         prep=ts-begin,sensitivity=end-ts,total=clock()-begin))
        draws.append(ids)
        print('freeze',j,s,t,l,len(edges),round(clock()-begin,3),flush=True)
    save('units.json',rows)
    save('submitted.gz',pack(ids=np.stack(draws),P=p,A=a))
    save('freeze.json',dict(prior=prev,torch=str(torch.__version__),numpy=np.__version__,arms=ARMS,
         raw=read(E169/'results/env.json')['raw'],hashes={p:sha(p) for p in
         ['units.json','submitted.gz','study.py','PROTOCOL.md']}))
    print('SHA',sha('submitted.gz'))

def measure(net,edges,x,y):
    z=audit.evaluate(net,x,256)
    correct=(z.argmax(1)==y).to(torch.int8)
    ce=F.cross_entropy(z,y,reduction='none').double()
    d=[]; gains=[]
    for e in edges:
        logits=audit.measured(net,[tuple(e)],x,256)
        d.append((logits.argmax(1)==y).to(torch.int8)-correct)
        gains.append(float((ce-F.cross_entropy(logits,y,reduction='none').double()).mean()))
    check(np.isfinite(gains).all(),'CE')
    return torch.stack(d).numpy(),np.array(gains)

def audit_all():
    manifest=read('freeze.json')
    for p,h in manifest['hashes'].items(): check(sha(p)==h,p)
    sub=unpack('submitted.gz')
    x,y=inputs(sub['A'])
    for j,row in enumerate(read('units.json')):
        net,ev,meta=parent(*row['unit'])
        check(meta==row['meta'],'parent')
        t=clock()
        d,ce=measure(net,row['edges'],x[j],y[j])
        elapsed=clock()-t
        check(net.digest()==meta['digest'],'rollback')
        save(f'a{j:02}.gz',pack(d=d,ce=ce,seconds=elapsed))
        print('complete',j,row['unit'],len(d),round(elapsed,3),flush=True)

if __name__=='__main__':
    try:
        (freeze if mode=='freeze' else audit_all)()
    finally:
        book[mode]=clock()-start
        save('budget.json',book)
        print(book)
