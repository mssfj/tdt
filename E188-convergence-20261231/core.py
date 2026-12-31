"""E188. Only codes and the fixed historical scales persist as model state."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys, json, time, hashlib, math, gzip, io
from pathlib import Path
from contextlib import contextmanager
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'tdt_mnist'
sys.path.insert(0,str(SRC))
import experiment_v59 as ref
from v7.model import Network
if not __debug__: raise RuntimeError('assertions required')
ref.setup()
clock=time.monotonic
SEEDS=[188005,188006]
RAW=['ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db','65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5']
def hashbuf(b): return hashlib.sha256(b).hexdigest()
def sha(p): return hashbuf(Path(p).read_bytes())
def read(p): return json.loads(Path(p).read_bytes())
def dump(p,x): ref.dump(p,x)
def save(p,x):
    p=Path(p);tmp=p.with_suffix('.tmp')
    torch.save(x,tmp);tmp.replace(p)
def sync(d):
    if str(d).startswith('cuda'): torch.cuda.synchronize()
def data():
    files=[SRC/'data/MNIST/raw'/f'train-{s}-ubyte' for s in ['images-idx3','labels-idx1']]
    assert list(map(sha,files))==RAW
    im=np.fromfile(files[0],np.uint8,offset=16).reshape(60000,28,28)
    y=np.fromfile(files[1],np.uint8,offset=8)
    idx=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()
    tr=idx[5000:55000]; val=idx[:5000]
    seq=np.random.default_rng(1880000).permutation(tr)
    return im,y,dict(train=tr,val=val,pilot=seq[5000:],audit=seq[:5000],diagnostic=idx[55000:])
def prepare(im,y,ids,device='cpu'):
    x=F.adaptive_avg_pool2d(torch.from_numpy(im[ids]).float().unsqueeze(1)/255,(9,10))
    return ((x-.1307)/.3081).flatten(1).to(device),torch.tensor(y[ids],dtype=torch.long,device=device)
def state(seed,device='cpu',codes=None):
    c,s=ref.initial(seed)
    if codes is not None: c=codes.cpu()
    return Network([c[ref.OFF[i]:ref.OFF[i+1]].view(size).to(device) for i,size in enumerate(ref.SHAPES)],s.to(device))
def flat(net): return torch.cat([c.flatten() for c in net.codes])
def validate(net,edges):
    old=[];seen=set()
    for l,v,u,t in edges:
        if not (all(isinstance(q,(int,np.integer)) for q in (l,v,u,t)) and 0<=l<16 and 0<=v<ref.SHAPES[l][0] and 0<=u<ref.SHAPES[l][1] and t in (-1,0,1) and (l,v,u) not in seen):
            raise ValueError('invalid target or repeated edge')
        seen.add((l,v,u))
        w=int(net.codes[l][v,u])
        if w==t: raise ValueError('noop')
        old.append((l,v,u,w))
    return old
def assign(net,e):
    l,v,u,t=e
    net.codes[l][v,u]=t
    net._mats[l][v,u]=net.scales[l]*t
@contextmanager
def temporary(net,edges):
    old=validate(net,edges)
    version=net.version
    try:
        for e in edges: assign(net,e)
        net.version+=1
        yield
    finally:
        for e in old: assign(net,e)
        net.version=version
def commit(net,e):
    validate(net,[e])
    assign(net,e);net.version+=1
    l,v,u,t=e
    assert int(net.codes[l][v,u])==t and net._mats[l][v,u]==net.scales[l]*t
def rng(s,r,i):return np.random.default_rng([188,s,r,i])
class Stream:
    def __init__(self,ids,seed):
        self.ids,self.seed,self.c=ids,seed,-1
    def batch(self,i):
        c,o=divmod(i*256,len(self.ids))
        if self.c!=c:
            self.arr=np.concatenate([rng(self.seed,0,j).permutation(self.ids) for j in (c,c+1)])
            self.c=c
        return self.arr[o:o+256]
    def layer(self,i): return int(rng(self.seed,1,i//16).permutation(16)[i%16])
def unlock(zero,last,i,N,already):
    return already or zero<128 or (len(last)==200 and sum(last)>=61) or (N is not None and i>=30*N)
def pool(w,l,edit,random):
    eligible=np.arange(len(w)) if edit else np.flatnonzero((w==0).any(1))
    receivers=random.permutation(eligible)[:8].tolist()
    rows=[random.permutation(np.arange(w.shape[1]) if edit else np.flatnonzero(w[v]==0)).tolist() for v in receivers]
    deficit=[max(0,16-len(a)) for a in rows]
    edges=[];group=[]
    while len(edges)<256 and any(rows):
        for g,(v,row) in enumerate(zip(receivers,rows)):
            if row and len(edges)<256:
                u=row.pop()
                for t in (-1,0,1):
                    if t!=w[v,u]:
                        edges.append((l,v,u,t));group.append(g)
    return receivers,edges,group,deficit
def margin(z,y):
    true=z.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    return true-z.scatter(-1,y.unsqueeze(-1),-torch.inf).amax(-1)
def residual(l):
    return None if l in (0,15) else ((l-1)//2 if l%2 else (l-2)//2)
def trace_subset(tr,l,idx,n):
    b=residual(l)
    return dict(version=tr['version'],residuals={} if b is None else {b:tr['residuals'][b][idx].repeat(n,1)})
class Buffers:
    def __init__(self,d):
        self.d=d
        self.out={m:torch.empty(16,64,m,device=d) for m in (10,81)}
        self.logits=torch.empty(8,256,10,device=d)
        self.seq=torch.arange(16,device=d)
        self.sgn=torch.tensor([-1.,1.]*8,device=d)
def rank(scores,m,k):
    assert np.isfinite(scores[:2*m]).all()
    winners=2*np.arange(m)+np.argmax(scores[:2*m].reshape(m,2),1)
    return winners[np.argsort(-scores[winners],kind='stable')][:k].tolist()
def choose(ids,d,g):
    if not ids:return None
    j=max(range(len(ids)),key=lambda q:(d[q],g[q],-ids[q]))
    return ids[j] if (d[j],g[j])>(0,0) else None
def proxy(net,tr,y,ids,l,w,draw,buf,k):
    vs,edges,group,_=draw
    m=margin(tr['logits'],y).cpu().numpy().astype(float)
    ix=np.lexsort((ids,np.abs(m)))[:64];tau=float(abs(m[ix]).max())
    n=len(edges)
    v,u,t=np.zeros((3,256),dtype=np.int64)
    v[:n],u[:n],t[:n]=np.array(edges).T[1:]
    dw=t-w[v,u];dw[n:]=0
    dz=(tr['inputs'][l][:,torch.as_tensor(u,device=buf.d)].T.contiguous()*net.scales[l]*torch.as_tensor(dw[:,None],device=buf.d,dtype=torch.float32)).cpu().numpy()
    amp=np.abs(dz).astype(float);delta=np.zeros(8)
    groups=np.zeros(256,dtype=int);groups[:n]=group
    for i in range(len(vs)):
        values=amp[groups==i];values=values[values>0]
        if values.size:delta[i]=np.median(values)
    idx=torch.as_tensor(ix,device=buf.d)
    out=buf.out[tr['outputs'][l].shape[1]]
    out.copy_(tr['outputs'][l][idx])
    rec=torch.tensor(vs+[0]*(8-len(vs)),device=buf.d).repeat_interleave(2)
    out[buf.seq,:,rec]+=buf.sgn[:,None]*torch.tensor(delta,device=buf.d,dtype=torch.float32).repeat_interleave(2)[:,None]
    z=net.suffix(out.flatten(0,1),l,trace_subset(tr,l,idx,16)).reshape(16,64,10)
    response=margin(z,y[idx].expand(16,64)).cpu().numpy().astype(float)
    den=np.repeat(delta,2)[:,None]
    table=np.divide(response-m[ix],den,out=np.zeros_like(response),where=den>0)
    dm=table[2*groups[:,None]+(dz[:,ix]>0),np.arange(64)]*amp[:,ix]
    score=(np.clip(m[ix]+dm,-tau,tau)-m[ix]).sum(1)
    assert np.isfinite(response).all() and np.isfinite(score).all()
    return rank(score,n//2,k),score,ix,tau,delta,z
@torch.no_grad()
def trial(net,x,y,ids,l,edit,seed,i,k,buf,debug=None):
    start=clock()
    w=net.codes[l].cpu().numpy().copy()
    draw=pool(w,l,edit,rng(seed,2,i))
    vs,edges,group,deficit=draw
    row=dict(i=i,l=l,edit=edit,vs=vs,deficit=deficit,physical=len(edges)//2,zero=int((w==0).sum()),size=w.size,
        offered=dict(Counter(f'{w[v,u]}>{t}' for _,v,u,t in edges)),pick=[],change=None,suffix=0)
    if not edges:return row
    tr=net.forward(x,trace=True)
    pick,score,ix,tau,delta,z=proxy(net,tr,y,ids,l,w,draw,buf,k)
    sync(x.device);middle=clock()
    for j,q in enumerate(pick):
        with temporary(net,[edges[q]]):buf.logits[j].copy_(net.forward(x))
    a=buf.logits[:len(pick)]
    base=tr['logits']
    d=(a.argmax(-1)==y).to(torch.int8)-(base.argmax(-1)==y).to(torch.int8)
    g=margin(a,y.expand(len(pick),-1)).double()-margin(base,y).double()
    d=d.cpu().numpy();g=g.cpu().numpy().mean(1)
    assert np.isfinite(g).all()
    count=d.sum(1).tolist()
    win=choose(pick,count,g)
    if debug is not None:
        debug.update(base=base.cpu().clone(),suffix=z.cpu().clone(),measured=a.cpu().clone(),score=score,ix=ix,edges=edges)
    if win is not None:
        e=edges[win];commit(net,e)
        row.update(change=e,old=int(w[e[1],e[2]]),transition=f'{w[e[1],e[2]]}>{e[3]}')
    row.update(pick=pick,win=win,count=count,g=g.tolist(),rescue=(d>0).sum(1).tolist(),loss=(d<0).sum(1).tolist(),
        receivers=[edges[q][1] for q in pick],score=score[pick].tolist(),tau=tau,delta=delta.tolist(),
        suffix=16,active=2*int(np.count_nonzero(delta)),select_s=middle-start,measure_s=clock()-middle)
    return row
def k_n(advantages,speeds):
    k=8 if min(advantages)>0 and sum(advantages)/2>.005 else 4
    return k,16*max(1,math.ceil(np.mean(speeds[k])*30/16))
def status(best,age,N,seconds):
    assert all(math.isfinite(x) and x>=0 for x in best)
    if seconds>=7200:return 'BUDGET'
    if len(best)>=51 and age>=20*N and (best[-21]==0 or (best[-21]-best[-1])/best[-21]<.001):return 'CONVERGED'
    return 'BUDGET' if len(best)>=241 else 'RUN'
