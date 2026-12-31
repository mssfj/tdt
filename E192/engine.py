from previous import *
from time import perf_counter as wall
import signal
torch.set_num_interop_threads(1)
assert torch.get_num_threads()==1 and not torch.cuda.is_available()
def sig(x):return hashbuf(np.asarray(x).tobytes())
def ce(z,y):return float(F.cross_entropy(z.double(),y))
def dg(z,z0,y):
    return [int((z.argmax(1)==y).sum()-(z0.argmax(1)==y).sum()),float((margin(z,y).double()-margin(z0,y).double()).mean())]
def decide(choices,values,policy):
    if not choices:return None,False
    def key(q):
        v=values[q]
        return (-v['dg'][0],-v['dg'][1],q) if policy=='R0' else (v['ce'],q)
    q=min(choices,key=key)
    return q,values[q]['dg']>[0,0] if 'dg' in values[q] else None
def predict(net,x,e):
    with temporary(net,[e]):return net.forward(x)
def source(net,buf,ids,l,seed,t,mode):
    x,y=prepare(im,labels,ids[:256])
    w=net.codes[l].numpy().copy()
    draw=pool(w,l,mode,rng(seed,2,t))
    tr=net.forward(x,trace=True)
    pick,scores,*_=proxy(net,tr,y,ids[:256],l,w,draw,buf,4) if draw[1] else ([],np.zeros(0))
    return x,y,w,draw,tr['logits'],pick,scores
class PathState:
    def __init__(self,s,r,p,lazy=False):
        self.s,self.r,self.p,self.lazy=s,r,p,lazy
        self.net,self.h=fork(s)
        self.buf=Buffers('cpu')
        self.elapsed=self.wall=0.
        self.full=self.suffix=self.t=0
        self.name=f'{s}-{r}-{p}'
    def step(self,b):
        t0=cpu()
        w0=wall()
        t=self.t
        l,ids,seed=b['l'],b['ids'],b['poolseed']
        h,net,p=self.h,self.net,self.p
        h['edit']=[True]*16
        h['edit'][l]=unlock(int((net.codes[l]==0).sum()),h['last'][l],K[self.s]*704+t,704,h['edit'][l])
        x,y,w,draw,base,pick,scores=source(net,self.buf,ids,l,seed,t,h['edit'][l])
        edges=draw[1]
        stats={q:{} for q in pick}
        if p=='RB' and pick:
            xb,yb=prepare(im,labels,ids[256:])
            for q in pick:stats[q]['ce']=ce(predict(net,xb,edges[q]),yb)
        active=pick
        if self.lazy and p=='RB' and pick:active=[min(pick,key=lambda q:(stats[q]['ce'],q))]
        for q in active:
            z=predict(net,x,edges[q])
            stats[q]['dg']=dg(z,base,y)
            if p=='RA':stats[q]['ce']=ce(z,y)
        q,ok=decide(pick,stats,p)
        e=edges[q] if ok else None
        if ok:commit(net,e)
        h['last'][l]=(h['last'][l]+[int(not ok)])[-200:]
        h['age']+=int(all(h['edit']))
        self.t+=1
        self.wall+=wall()-w0
        self.elapsed+=cpu()-t0
        self.full+=1+len(active)+(len(pick) if p=='RB' else 0)
        self.suffix+=int(bool(edges))
        return dict(l=l,t=t,pick=pick,stats=stats,leader=q,accept=ok,change=e,
            old=int(w[e[1],e[2]]) if ok else None,physical=len(edges)//2,edges=edges,scores=scores[:len(edges)],
            mode=h['edit'][l],age=h['age'],version=net.version,digest=net.digest(),history_sha=hashbuf(bytes(sum(h['last'],[]))))
    def cost(self):
        return dict(cpu=self.elapsed,wall=self.wall,full=self.full,suffix=self.suffix,examples=256*self.full+1024*self.suffix,n=self.t)
def check_parents():
    for s in range(3):
        for key in ['codes','exposure']:
            with np.load(f'parent{s}.npz') as a,np.load(f'ref/parent{s}.npz') as b:
                assert np.array_equal(a[key],b[key])
        assert read(f'proof{s}.json')==read(f'ref/proof{s}.json')
        net,h=fork(s)
        assert net.digest()==h['digest']
def check_old(row,old,p):
    for key in ('mode','version','age','history_sha','pick','t','l'):
        assert row[key]==old[key],key
    assert row['digest']==old['after']
    assert [row['leader'],row['accept']]==old['choices'][p]
    assert (list(row['change']) if row['change'] else None)==old['change']
    assert np.array_equal(row['edges'],old['edges']) and np.array_equal(row['scores'],old['scores'])
    for i,v in row['stats'].items():
        a=old['stats'][str(i)]
        if 'dg' in v:assert v['dg']==[a['d'],a['g']]
        if 'ce' in v:assert v['ce']==a[p[1]]
def oldpath():
    check_parents()
    plan=read('ref/plan.json')['blocks']
    costs=[]
    passed=0
    for s in range(3):
        for r in range(2):
            ids=plan[f'{s}-{r}']
            refrows=read(f'ref/traj-{s}-{r}-RB.json')['rows']
            a,b=[PathState(s,r,'RB',lazy) for lazy in [False,True]]
            for i,item in enumerate(ids):
                if cpu()>=178:raise TimeoutError('lazy budget')
                item['ids']=np.array(item['ids'])
                for branch in ([a,b] if i%2 else [b,a]):
                    row=branch.step(item)
                    check_old(row,refrows[i],'RB')
                passed+=1
            costs.append(dict(name=a.name,full=a.cost(),lazy=b.cost()))
            print('lazy checks',passed,cpu(),flush=True)
    orig,lazy=[sum(v[k]['cpu'] for v in costs) for k in ('full','lazy')]
    return dict(passed=passed,details=costs,original=orig,lazy=lazy,adopt=passed==768 and lazy<orig)
if __name__=='__main__':
    def timeout(*args):raise TimeoutError('lazy budget')
    signal.signal(signal.SIGXCPU,timeout)
    resource.setrlimit(resource.RLIMIT_CPU,(179,180))
    try:result=oldpath()
    except (TimeoutError,AssertionError) as ex:
        import traceback
        traceback.print_exc()
        result=dict(adopt=False,reason=repr(ex))
    write('lazy',dict(**result,cpu=cpu()))

