"""E193 paired trajectories; nothing in this file manages a host."""
import sys,copy,time,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from core import *
import fixtures
N=704
SWITCH=30*N
SEEDS=list(range(193001,193007))
CAL=193099
POLICIES=['R0','RA','RB','S']
FRACTIONS=[10,25,50,75,100]
def h(x):return hashbuf(np.ascontiguousarray(x).tobytes())
def order(s):
    j=SEEDS.index(s)%3
    return ['R0']+['RA','RB','S'][j:]+['RA','RB','S'][:j]
def plan(out):
    files=sorted(Path('raw').glob('train-*'))
    assert list(map(sha,files))==RAW
    ids=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    hold=np.random.default_rng([193,0]).choice(ids,5120,replace=False)
    train=ids[~np.isin(ids,hold)]
    assert len(train)==44880 and len(set(hold))==5120
    config=dict(seeds=SEEDS,calibration=CAL,N=N,K=4,switch=SWITCH,cycle=16,orders=[order(s) for s in SEEDS],
            train_sha=h(train),raw=RAW,D=hold[:4096].tolist(),Q=hold[4096:].tolist(),stream='E188 Stream and pool; B [193,s,i,3] uniform complement')
    path=out/'plan.json'
    if path.exists():assert read(path)==config
    else:dump(path,config)
    return train,hold
def dataset(train,device):
    im=np.fromfile('raw/train-images-idx3-ubyte',np.uint8,offset=16).reshape(-1,28,28)
    targets=np.fromfile('raw/train-labels-idx1-ubyte',np.uint8,offset=8)
    x,y=prepare(im,targets,train,device)
    a=torch.zeros(60000,90,device=device)
    b=torch.full((60000,),-1,dtype=torch.long,device=device)
    idx=torch.as_tensor(train,device=device)
    a.index_copy_(0,idx,x);b.index_copy_(0,idx,y)
    return a,b
def get(data,ids):
    i=torch.as_tensor(ids,device=data[0].device)
    return tuple(t.index_select(0,i) for t in data)
def samples(stream,i):
    a=stream.batch(i)
    # Stable train ordering for the complement; never touch either audit set.
    b=np.random.default_rng([193,stream.seed,i,3]).choice(stream.ids[~np.isin(stream.ids,a)],256,replace=False)
    return a,b
def mode(h,l,zero):
    if h['i']>=SWITCH:h['edit']=[True]*16
    h['edit'][l]=unlock(zero,h['last'][l],h['i'],N,h['edit'][l])
    return h['edit'][l]
def update(h,l,ok):
    h['last'][l]=(h['last'][l]+[int(not ok)])[-200:]
    h['age']+=int(all(h['edit']))
    if h['i']>=SWITCH and ok:h['diag']=h['i']//N
    h['i']+=1
def statehash(h):
    return hashbuf(json.dumps(h,sort_keys=True,separators=(',',':')).encode())
def objective(z,y):return float(F.cross_entropy(z.double(),y))
def dg(z,base,y):
    return [int((z.argmax(1)==y).sum()-(base.argmax(1)==y).sum()),
            float((margin(z,y).double()-margin(base,y).double()).cpu().numpy().mean())]
def measure(net,x,e):
    with temporary(net,[e]):return net.forward(x)
def winner(p,pick,values):
    if not pick:return None
    def key(q):
        if p=='R0':
            d,g=values[q]['dg']
            return -d,-g,q
        return values[q]['ce'],q
    return min(pick,key=key)
class PathState:
    def __init__(self,s,ids,device,snap=None):
        self.device=device
        self.ids=ids
        self.stream=Stream(ids,s)
        self.net=state(s,device)
        self.buf=Buffers(device)
        self.meta=dict(s=s,i=0,last=[[] for _ in range(16)],edit=[False]*16,age=0,diag=-1)
        self.cost=0.
        self.full=self.suffix=0
        if snap is not None:self.restore(snap)
    @property
    def i(self):return self.meta['i']
    def snapshot(self):
        return dict(meta=copy.deepcopy(self.meta),codes=flat(self.net).cpu().clone(),scale=self.net.scales.cpu().clone(),
            digest=self.net.digest(),version=self.net.version,train=h(self.ids),rng=[self.stream.seed,self.i],
            cost=self.cost,full=self.full,suffix=self.suffix)
    def restore(self,a):
        s=self.stream.seed
        assert a['rng']==[s,a['meta']['i']] and a['meta']['s']==s and h(self.ids)==a['train']
        self.meta=copy.deepcopy(a['meta'])
        self.net=state(s,self.device,a['codes'])
        self.net.version=a['version']
        self.stream=Stream(self.ids,s)
        assert torch.equal(self.net.scales.cpu(),a['scale']) and self.net.digest()==a['digest']
        self.cost,self.full,self.suffix=a['cost'],a['full'],a['suffix']
    def step(self,data,policy,lazy):
        net=self.net
        s=self.stream.seed
        i=self.i
        sync(self.device)
        start=clock()
        p='RB' if policy=='S' and i>=SWITCH else 'R0' if policy=='S' else policy
        l=self.stream.layer(i)
        a,b=samples(self.stream,i)
        x,y=get(data,a)
        w=net.codes[l].cpu().numpy().copy()
        edit=mode(self.meta,l,int((w==0).sum()))
        draw=pool(w,l,edit,rng(s,2,i))
        edges=draw[1]
        pick=[];scores=np.empty(0);values={};e=None;q=None;ok=False
        full=0
        if edges:
            tr=net.forward(x,trace=True)
            pick,scores,*_=proxy(net,tr,y,a,l,w,draw,self.buf,4)
            base=tr['logits']
            values={j:{} for j in pick}
            active=pick
            if p=='RB':
                xb,yb=get(data,b)
                for j in pick:values[j]['ce']=objective(measure(net,xb,edges[j]),yb)
                if lazy:active=[winner(p,pick,values)]
            for j in active:
                z=measure(net,x,edges[j])
                values[j]['dg']=dg(z,base,y)
                if p=='RA':values[j]['ce']=objective(z,y)
            q=winner(p,pick,values)
            ok=values[q]['dg']>[0,0]
            if ok:
                e=edges[q]
                commit(net,e)
            full=1+len(active)+(len(pick) if p=='RB' else 0)
        update(self.meta,l,ok)
        sync(self.device)
        self.cost+=clock()-start
        self.full+=full
        self.suffix+=int(bool(edges))
        return dict(i=i,l=l,edit=edit,policy=p,physical=len(edges)//2,deficit=draw[3],pick=pick,top=[edges[j] for j in pick],
             scores=scores[pick].tolist(),values=values,leader=q,accept=ok,change=e,old=int(w[e[1],e[2]]) if ok else None,
             pool=h(np.array(edges,dtype=np.int16)),scorehash=h(scores[:len(edges)]),ids=h(np.concatenate([a,b])),
             full=full,suffix=int(bool(edges)),cost=self.cost)
def oracle(branch,data):
    i=branch.i
    a=branch.stream.batch(i)
    l=branch.stream.layer(i)
    edit=mode(branch.meta,l,int((branch.net.codes[l]==0).sum()))
    debug={}
    r=trial(branch.net,*get(data,a),a,l,edit,branch.stream.seed,i,4,branch.buf,debug)
    update(branch.meta,l,r['change'] is not None)
    return r,debug
def compare(r,x,d,branch,other):
    assert r['l']==x['l'] and r['pick']==x['pick'] and r['edit']==x['edit']
    assert r['change']==x['change'] and (r['leader'] if r['accept'] else None)==x.get('win')
    if r['physical']:
        assert r['pool']==h(np.array(d['edges'],dtype=np.int16))
        assert r['scorehash']==h(d['score'][:len(d['edges'])])
        assert [r['values'][j]['dg'] for j in r['pick']]==[list(t) for t in zip(x['count'],x['g'])]
        assert r['leader']==max(r['pick'],key=lambda j:(*r['values'][j]['dg'],-j))
    assert branch.meta==other.meta and branch.net.digest()==other.net.digest() and branch.net.version==other.net.version

