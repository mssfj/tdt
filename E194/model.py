from engine import *
import legacy as old
from collections import defaultdict
from contextlib import nullcontext
from itertools import chain
SEEDS=[194001,194002,194003]
PILOT=194099
LAYERS=[0,5,10,15]
KS=[0,1,2,4,8,16,32]
def split():
    ids=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    oldids=np.random.default_rng([193,0]).choice(ids,5120,replace=False)
    remaining=ids[~np.isin(ids,oldids)]
    fresh=np.random.default_rng([194,0]).choice(remaining,7168,replace=False)
    sets=dict(zip(['D2','Qaudit','Qbranch','Vsel'],np.split(fresh,[4096,5120,6144])))
    sets['train']=remaining[~np.isin(remaining,fresh)]
    assert len(sets['train'])==37712 and len(set(chain(oldids,*sets.values())))==50000
    return sets
def fingerprint():
    return {k:dict(n=len(a),sha=h(a.astype('<i8'))) for k,a in split().items()}
def phase(t):
    return 0 if t<30 else 1 if t<900 else 2
def triple(ids,b,gen):
    a=gen.choice(len(ids),3*b,replace=False)
    return np.split(ids[a],3)
def tensors_size(x):
    if isinstance(x,torch.Tensor):return x.nelement()*x.element_size()
    if isinstance(x,dict):return sum(map(tensors_size,x.values()))
    if isinstance(x,(list,tuple)):return sum(map(tensors_size,x))
    return 0
def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [cpu(v) for v in x]
    return copy.deepcopy(x)
def load(f):return torch.load(f,map_location='cpu',weights_only=True)
def tracehash(t):return h(t.detach().cpu().numpy())
def sign(c):return bool((c.abs()<=1).all())
def timed(d):
    sync(d);return clock()
class Current(PathState):
    def step(self,data,policy,lazy=True):
        use_ce=policy=='C'
        if use_ce:policy='S'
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
                if use_ce:values[j]['a_ce']=objective(z,y)
                if p=='RA':values[j]['ce']=objective(z,y)
            q=winner(p,pick,values)
            ok=values[q]['dg']>[0,0]
            if use_ce:
                parent=objective(base,y)
                values[q]['parent']=parent
                ok=values[q]['a_ce']<parent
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

def sensitivity(c,s,l,x,y,radius,chunk=8):
    m=ref.matrices(c,s)
    tr=old.model_trace(x,m)
    z=tr['outputs'][l]
    eps=radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
    b,d=z.shape
    out=[]
    for unit in torch.eye(d,device=x.device).split(chunk):
        n=len(unit)
        delta=unit[:,None,:]*eps[None,:,:]
        logits=old.stable_suffix(torch.cat([z+delta,z-delta]),l,tr,m,'relu',c,s)
        loss=F.cross_entropy(logits.reshape(-1,10),y.repeat(2*n),reduction='none').view(2,n,b)
        out.append((loss[0]-loss[1])/(2*eps.T))
    return (torch.cat(out)@tr['inputs'][l]/b*s[l]).flatten()
def ema(mem,l,g):
    if l not in mem:mem[l]=[torch.zeros_like(g),torch.zeros_like(g),0]
    a,b,t=mem[l];t+=1;mem[l][2]=t
    a.mul_(.9).add_(g,alpha=.1)
    b.mul_(.99).addcmul_(g,g,value=.01)
    return (a/(1-.9**t))/((b/(1-.99**t)).sqrt()+1e-8)
def local(c,l):return c[ref.OFF[l]:ref.OFF[l+1]]
def ranked(base,score,ix=None,all_dirs=False):
    if ix is None:ix=torch.arange(len(base),device=base.device)
    vals=score[ix];w=base[ix]
    neg=torch.where(w>-1,-vals,torch.inf)
    pos=torch.where(w<1,vals,torch.inf)
    if all_dirs:
        neg=neg*(w.float()+1).clamp_min(1)
        pos=pos*(1-w.float()).clamp_min(1)
    cost,idx=torch.stack([neg,pos],1).min(1)
    order=torch.argsort(cost,stable=True)[:32]
    target=(idx.long()*2-1)
    if not all_dirs:target=target+w
    return ix[order],torch.where(cost[order]<0,target[order],w[order]).to(torch.int8)
def proposals(base,ix,target,shape='nested'):
    rows=[]
    sizes=KS if shape=='nested' else [0,1] if shape=='best' else list(range(7))
    for k in sizes:
        row=base.clone()
        j=slice(k-1,k) if k and shape=='singles' else slice(k)
        row[ix[j]]=target[j]
        rows.append(row)
    return torch.stack(rows)
def logits(c,s,l,row,x):
    m=ref.matrices(c,s)
    m[l]=row.view(ref.SHAPES[l]).float()*s[l]
    return old.model_forward(x,m)
def choose_rows(c,s,l,rows,select,guard,rule='guard'):
    x,y=select
    z=[logits(c,s,l,row,x) for row in rows]
    losses=torch.stack([F.cross_entropy(v,y) for v in z])
    if not torch.isfinite(losses).all():raise ArithmeticError()
    q=int(losses.argmin())
    changed=q!=0 and not torch.equal(rows[q],rows[0])
    evidence=None;ok=changed
    if changed and rule!='none':
        x,y=guard
        before,after=[logits(c,s,l,rows[j],x) for j in [0,q]]
        if rule=='class':
            evidence=dg(after,before,y)
            ok=evidence>[0,0]
        else:
            evidence=[float(F.cross_entropy(v,y)) for v in (before,after)]
            ok=evidence[1]<evidence[0]
    return q,ok,losses.tolist(),evidence
def delta(base,child):
    idx=(child!=base).nonzero().flatten()
    return [idx.tolist(),base[idx].tolist(),child[idx].tolist()]
class Historical:
    def __init__(self,seed,ids,d,snap=None):
        self.seed,self.ids,self.d=seed,ids,d
        self.c,self.s=[v.to(d) for v in ref.initial(seed)]
        self.i=0;self.stage=0;self.mem={}
        self.gen=np.random.default_rng(745000+seed)
        if snap:
            self.c=snap['codes'].to(d).clone()
            assert torch.equal(self.s.cpu(),snap['scale'])
            self.i=snap['i'];self.stage=snap['stage']
            self.mem={k:[a.to(d).clone(),b.to(d).clone(),t] for k,(a,b,t) in snap['mem'].items()}
            if 'rng' in snap:self.gen.bit_generator.state=snap['rng']
    def snapshot(self):
        return cpu(dict(seed=self.seed,codes=self.c,scale=self.s,i=self.i,stage=self.stage,mem=self.mem,rng=self.gen.bit_generator.state,train=h(self.ids)))
    def reset(self,stage):
        assert stage==self.stage+1
        self.mem.clear();self.stage=stage
    def step(self,data,small=False):
        l=self.i%16;b=[128,512,8192][self.stage] if not small else 8
        radius=[.05,.05,.01][self.stage]
        ids=triple(self.ids,b,self.gen)
        (x,y),sel,guard=[get(data,v) for v in ids]
        g=sensitivity(self.c,self.s,l,x,y,radius)
        score=ema(self.mem,l,g)
        base=local(self.c,l)
        ix,t=ranked(base,score)
        rows=proposals(base,ix,t)
        q,ok,losses,ev=choose_rows(self.c,self.s,l,rows,sel,guard)
        assert sign(rows) and (rows-base).abs().max()<=1 and torch.isfinite(score).all()
        changes=delta(base,rows[q])
        if ok:base.copy_(rows[q])
        self.i+=1
        return dict(i=self.i-1,l=l,b=b,stage=self.stage,ids=h(np.concatenate(ids)),ix=ix.tolist(),targets=t.tolist(),g=tracehash(g),ema=tracehash(score),moments=self.mem[l][2],losses=losses,q=q,ev=ev,changes=changes,accept=ok)
