from audit import *
from copy import deepcopy
from collections import Counter
K=[40,107,110]
policies=['R0','RA','RB']
def plan():
    hold=np.random.default_rng([191,0,0,0,0]).choice(train,5120,replace=False)
    available=np.setdiff1d(train,hold)
    blocks={}
    for s in range(3):
        for r in range(2):
            seq=[]
            for t in range(128):
                layer=int(np.random.default_rng([191,s,r,t//16,1]).permutation(16)[t%16])
                ids=np.random.default_rng([191,s,r,t,2]).choice(available,512,replace=False)
                seq.append(dict(t=t,l=layer,ids=ids,ids_sha=hashbuf(ids.tobytes()),poolseed=191000+s*10+r))
            blocks[f'{s}-{r}']=seq
    write('plan',dict(hold=hold,hold_sha=hashbuf(hold.tobytes()),train=hashbuf(train.tobytes()),
        streams=['[191,0,0,0,0] D then Q','[191,s,r,t//16,1] layer','[191,s,r,t,2] A then B','[188,191000+10*s+r,2,t] pool'],blocks=blocks))
    return blocks,hold
def fork(s):
    info=read(f'proof{s}.json')[str(K[s])]
    with np.load(f'parent{s}.npz') as a:
        net=state(s,codes=torch.from_numpy(a['codes']))
    net.version=info['version']
    assert net.digest()==info['digest'] and all(info['edit'])
    return net,info
def forward(net,x,edge=None):
    with temporary(net,[edge] if edge is not None else []):
        return torch.cat([net.forward(a) for a in x.split(256)])
def loss(z,y):return float(F.cross_entropy(z.double(),y))
def rankers(pick,stats):
    if not pick:return {p:[None,False] for p in policies}
    def dg(q):return stats[q]['d'],stats[q]['g']
    keys=[lambda q:(-dg(q)[0],-dg(q)[1],q),lambda q:(stats[q]['A'],q),lambda q:(stats[q]['B'],q)]
    result={}
    for p,key in zip(policies,keys):
        q=min(pick,key=key)
        result[p]=[q,dg(q)>(0,0)]
    return result
def schedule(fixed,step,q,d):
    for n,g in [(128,16),(128,32),(64,32)]:
        forecast=fixed+step*(18*n-144)+q*(18*n//g-(9 if g==16 else 0))+d*27
        if forecast<=7200:return n,g,forecast
    raise RuntimeError('INCONCLUSIVE: budget')
class Branch:
    def __init__(self,s,r,p):
        self.s,self.r,self.p=s,r,p
        self.net,self.info=fork(s)
        if p=='R0':self.ref,self.history=fork(s)
        self.buf=Buffers('cpu')
        self.rows=[]
        self.time=Counter()
        self.count=Counter()
        self.seen={}
        self.flipped=set()
        self.name=f'{s}-{r}-{p}'
    def charge(self,role,start,n=0):
        self.time[role]+=cpu()-start
        self.count[role]+=n
    def endpoint(self,x,phase,vault):
        start=cpu()
        vault[self.name+'-'+phase]=forward(self.net,x).numpy()
        self.charge('D',start,16)
    def step(self,b,interval,qx,vault):
        t,l,ids,seed=b['t'],b['l'],b['ids'],b['poolseed']
        net=self.net
        before=net.digest()
        info=self.info
        i=K[self.s]*704+t
        assert t==len(self.rows) and i>=21120
        start=cpu()
        x,y=prepare(im,labels,ids[:256])
        w=net.codes[l].numpy().copy()
        info['edit']=[True]*16
        edit=unlock(int((w==0).sum()),info['last'][l],i,704,info['edit'][l])
        draw=pool(w,l,edit,rng(seed,2,t))
        edges=draw[1]
        tr=net.forward(x,trace=True)
        if edges:pick,score,*_=proxy(net,tr,y,ids[:256],l,w,draw,self.buf,4)
        else:pick,score=[],np.zeros(0)
        assert len({edges[z][:3] for z in pick})==len(pick)
        self.charge('proxy',start,1)
        self.count['suffix']+=int(bool(edges))
        start=cpu()
        base=tr['logits']
        a={z:forward(net,x,edges[z]) for z in pick}
        stats={}
        for z,o in a.items():
            right=o.argmax(1)==y
            initial=base.argmax(1)==y
            stats[z]=dict(d=int(right.sum()-initial.sum()),g=float((margin(o,y).double()-margin(base,y).double()).mean()),
                wc=int((right&~initial).sum()),cw=int((initial&~right).sum()))
        self.charge('gateA',start,len(pick))
        start=cpu()
        a0=loss(base,y)
        for z in pick:stats[z]['A']=loss(a[z],y)
        self.charge('CE_A',start)
        start=cpu()
        xb,yb=prepare(im,labels,ids[256:])
        b0=loss(forward(net,xb),yb)
        for z in pick:stats[z]['B']=loss(forward(net,xb,edges[z]),yb)
        self.charge('B',start,1+len(pick))
        start=cpu()
        choices=rankers(pick,stats)
        win,ok=choices[self.p]
        e=edges[win] if ok else None
        self.charge('rank',start)
        assert net.digest()==before
        if (t+1)%interval==0:
            start=cpu()
            vault[self.name+f'-q{t+1}']=np.stack([forward(net,qx,edge).numpy() for edge in [None]+[edges[z] for z in pick]])
            self.charge('Q',start,4*(1+len(pick)))
            assert net.digest()==before
        if self.p=='R0':
            start=cpu()
            h=self.history
            assert self.ref.digest()==before
            h['edit']=[True]*16
            h['edit'][l]=unlock(int((self.ref.codes[l]==0).sum()),h['last'][l],i,704,h['edit'][l])
            debug={}
            rr=trial(self.ref,x,y,ids[:256],l,h['edit'][l],seed,t,4,self.buf,debug)
            h['last'][l]=(h['last'][l]+[int(rr['change'] is None)])[-200:]
            h['age']+=int(all(h['edit']))
            assert rr['pick']==pick and rr['change']==e and rr.get('win')==(win if ok else None)
            if edges:
                assert edges==debug['edges'] and np.array_equal(debug['score'],score)
                assert torch.equal(base,debug['base']) and torch.equal(torch.stack(list(a.values())),debug['measured'])
                assert [stats[z]['d'] for z in pick]==rr['count'] and [stats[z]['g'] for z in pick]==rr['g']
            self.charge('reference',start,(1+len(pick)) if edges else 0)
            self.count['ref_suffix']+=int(bool(edges))
        start=cpu()
        flip=undo=reflip=False
        old=None
        if e:
            old=int(w[e[1],e[2]])
            flip=old*e[-1]==-1
            key=e[:3]
            undo=self.seen.get(key)==e[3]
            reflip=flip and key in self.flipped
            self.seen[key]=old
            if flip:self.flipped.add(key)
            commit(net,e)
        info['last'][l]=(info['last'][l]+[int(not ok)])[-200:]
        info['age']+=int(all(info['edit']))
        self.charge('update',start)
        if self.p=='R0':
            assert self.ref.digest()==net.digest() and self.ref.version==net.version and h['last']==info['last'] and h['edit']==info['edit'] and h['age']==info['age']
        self.rows.append(dict(t=t,l=l,ids_sha=b['ids_sha'],before=before,after=net.digest(),mode=edit,
            reject200=sum(info['last'][l]),history_sha=hashbuf(bytes(sum(info['last'],[]))),age=info['age'],version=net.version,
            receivers=draw[0],deficit=draw[3],edges=edges,scores=score[:len(edges)],pick=pick,missing=4-len(pick),
            stats=stats,stay=dict(d=0,g=0,A=a0,B=b0),choices=choices,change=e,old=old,flip=flip,undo=undo,reflip=reflip))
def main():
    prep=read('prep.json')['cpu']
    cap=int(7200-prep)
    resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    blocks,hold=plan()
    plan_sha=sha('plan.json')
    dx,_=prepare(im,labels,hold[:4096])
    qx,_=prepare(im,labels,hold[4096:])
    branches=[Branch(s,r,p) for r in range(2) for s in range(3) for p in policies]
    vault={}
    for b in branches[:9]:b.endpoint(dx,'initial',vault)
    d=sum(b.time['D'] for b in branches)/9
    start=cpu()
    for b in branches[:9]:
        for item in blocks[f'{b.s}-{b.r}'][:16]:b.step(item,16,qx,vault)
    elapsed=cpu()-start
    q=sum(b.time['Q'] for b in branches)/9
    unit=(elapsed-9*q)/144
    fixed=cpu()+prep
    n,g,forecast=schedule(fixed,unit,q,d)
    write('budget',dict(n=n,interval=g,fixed=fixed,step=unit,q=q,d=d,forecast=forecast,plan_sha=plan_sha))
    print('pilot',fixed,unit,q,d,n,g,forecast,flush=True)
    for j,b in enumerate(branches):
        if j>=9:b.endpoint(dx,'initial',vault)
        for item in blocks[f'{b.s}-{b.r}'][len(b.rows):n]:b.step(item,g,qx,vault)
        assert len(b.rows)==n
        b.endpoint(dx,'end',vault)
        write('traj-'+b.name,dict(name=b.name,rows=b.rows,time=dict(b.time),count=dict(b.count),history=b.info['last']))
        np.save('end-'+b.name,flat(b.net).numpy())
        print('completed',j+1,cpu()+prep,flush=True)
    assert sha('plan.json')==plan_sha and len(branches)==18 and all(len(b.rows)==n for b in branches)
    # No prediction is reduced, printed or passed to a decision before this barrier.
    np.savez('predictions.npz',**vault)
    write('complete',dict(cpu=cpu()+prep,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        branches=[b.name for b in branches],predictions=sha('predictions.npz'),
        logs={b.name:sha('traj-'+b.name+'.json') for b in branches},r0_checks=6*n))
if __name__=='__main__':main()

