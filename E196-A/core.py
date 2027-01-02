import numpy as np,time,resource
cpu=time.process_time
wall=time.perf_counter
EPS=1e-12
def rng(t,s,k):return np.random.default_rng([196,t,s,k])
def weights(t,s,k):return rng(t,s,k).integers(-1,2,(2 if k==6 else 3,8,8)).astype(float)
def act(z):return np.clip(np.rint(z),0,127)
def forward(x,w):
    for a in w[:2]:x=act(x@a.T*.5)
    return x@w[2].T*.5
def soft(a):
    p=np.exp(a-a.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)
def sample(t,s,Q=False):
    n=1024 if Q else (8 if t==3 else 384)
    g=rng(t,s,4 if Q else 2);u=rng(t,s,5 if Q else 3)
    teacher=weights(t,s,0)
    if t%2==0:
        x=g.integers(-4,5,(n,8)).astype(float)
        if t==2:
            x[:,:2]=g.permutation(np.tile([[-4,-4],[-4,4],[4,-4],[4,4]],(n//4,1)))
            return x,np.tile(np.sign(x[:,0]*x[:,1])[:,None],(1,8)),0.
        return x,forward(x,teacher),0.
    emb=np.random.default_rng(19616).integers(-4,5,(8,4))
    if n==8:return emb[g.integers(8,size=(8,2))].reshape(8,8).astype(float),u.permutation(8),0.
    ctx=g.integers(8,size=(n//16,2));xs=[];ys=[];sat=0
    for _ in range(16):
        x=emb[ctx].reshape(-1,8).astype(float)
        p=soft(forward(x,teacher)/4)
        y=(u.random(len(x))[:,None]>p.cumsum(1)).sum(1)
        sat+=sum(p.max(1)>.999)
        ctx=np.stack([ctx[:,1],y],1)
        xs.append(x);ys.append(y)
    return np.concatenate(xs),np.concatenate(ys),sat/n
def loss(z,y):
    if y.ndim==2:return ((z-y)**2).mean(-1)
    a=z*.25
    m=a.max(-1)
    return m+np.log(np.exp(a-m[...,None]).sum(-1))-a[...,np.arange(len(y)),y]
def center(x):return x-x.mean(-2,keepdims=True)
def gram(h,y):
    z=center(h);v=center(np.eye(8)[y] if y.ndim==1 else y)
    tr=z.swapaxes(-1,-2)
    sq=lambda a:(a*a).sum((-1,-2))
    return 1-sq(tr@v)/(np.sqrt(sq(tr@z)*sq(v.T@v))+EPS)
def objective(name,h,y,head):
    return gram(h,y) if name[0]=='M' else loss(h@head.T*.5,y).mean(-1)
def best(v):
    j=int(v.argmin())
    return j if v[0]-v[j]>EPS*max(1,abs(v[0])) else 0
def edits(a,e):
    w=np.repeat(a[None],3,0)
    w.reshape(3,-1)[1:,e]=[v for v in (-1,0,1) if v!=a.flat[e]]
    return w
def local(x,y,a,e,name,head):
    trial=edits(a,e)
    h=act(x@trial.transpose(0,2,1)*.5)
    v=objective(name,h,y,head)
    return trial[best(v)]
def globalstep(x,y,w,l,e):
    trial=edits(w[l],e)
    z=x
    for j,a in enumerate(w):
        z=z@(trial.transpose(0,2,1) if l==j else a.T)*.5
        if j<2:z=act(z)
    return trial[best(loss(z,y).mean(-1))]
def fstep(x,y,w,l,ix,m,v,num,count):
    p,a,g=ix.reshape(3,128)
    h=x[p]
    for mat in w[:l]:h=act(h@mat.T*.5)
    z=h@w[l].T*.5
    eps=.05*np.maximum(.1,np.sqrt((z*z).mean(1)))
    delta=np.eye(8)[:,None,:]*eps[None,:,None]
    b=np.concatenate([z+delta,z-delta])
    for mat in w[l+1:]:b=act(b)@mat.T*.5
    d=loss(b,y[p])
    grad=((d[:8]-d[8:])/(2*eps))@h/256
    num[l]+=1
    m[l]=.9*m[l]+.1*grad;v[l]=.99*v[l]+.01*grad**2
    score=m[l]/(1-.9**num[l])/(np.sqrt(v[l]/(1-.99**num[l]))+1e-8)
    step=-np.sign(score)
    step[np.abs(w[l]+step)>1]=0
    ids=np.argsort((score*step).ravel(),kind='stable')
    opts=[w.copy()]
    for k in (1,2,4,8,16,32)[:count]:
        trial=w.copy()
        trial[l].flat[ids[:k]]+=step.flat[ids[:k]]
        opts.append(trial)
    q=best(np.array([loss(forward(x[a],b),y[a]).mean() for b in opts]))
    if q and best(np.array([loss(forward(x[g],opts[j]),y[g]).mean() for j in [0,q]])):
        return opts[q][l],1
    return w[l],int(q>0)
def read(x,y,w,init,g,extra,repeat=None):
    w[2]=init[2]
    h=act(act(x@w[0].T*.5)@w[1].T*.5)
    steps=0;changes=0
    while steps<128 or (steps<repeat if repeat!=None else cpu()<extra):
        if steps==128 and extra and repeat==None:extra=cpu()+.12
        if steps%64==0:order=g.permutation(64)
        e=order[steps%64]
        a=edits(w[2],e)
        j=best(loss(h@a.transpose(0,2,1)*.5,y).mean(-1))
        w[2]=a[j]
        changes+=int(j>0);steps+=1
    return steps,changes
def train(t,s,x,y,name,mode,replay=None,swap=None,target=None):
    start=cpu();wc=wall()
    init=weights(t,s,1)
    if swap!=None:init[swap:]*=-1
    w=init.copy()
    head=weights(t,s,6) if name[0]=='P' else [None,None]
    labels=rng(t,s,7).permutation(y) if name.endswith('pi') else y
    batch=rng(t,s,8);gen=rng(t,s,10 if target==None else 11)
    m=np.zeros_like(w);v=m.copy();num=[0]*3
    seq=[];guards=changes=attempts=0;objtime=0.
    setup=cpu()-start
    def more():
        if name.startswith('I'):return False
        if replay:return len(seq)<replay['steps']
        if mode=='count':return attempts<256
        if target!=None:return changes<target and cpu()-start<.48
        return cpu()-start<.12
    while more():
        j=len(seq);ix=batch.permutation(len(x))
        p=ix[:128];a=x[p];b=labels[p]
        tic=cpu()
        if name=='F':
            l=j%3
            count=min(6,256-attempts) if mode=='count' else 6
            new,q=fstep(x,y,w,l,ix,m,v,num,count)
            guards+=q;attempts+=count
        elif name=='N':
            l,e=divmod(int(gen.integers(128)),64)
            new=globalstep(a,b,w,l,e);attempts+=2
        else:
            l,e=divmod(j%128,64)
            if l:a=act(a@w[0].T*.5)
            new=local(a,b,w[l],e,name,head[l]);attempts+=2
        objtime+=cpu()-tic
        changed=np.flatnonzero(new!=w[l])
        seq.append([l,[(int(e),int(new.flat[e])) for e in changed]])
        changes+=int(len(changed)>0)
        w[l]=new
    front=cpu()-start
    native=w[2].copy()
    tic=cpu()
    steps,rc=read(x,y,w,init,rng(t,s,9),tic+.12 if name=='Iextra' else 0,replay['read'] if replay else None)
    sec=cpu()-start
    return dict(weights=w.astype(int).tolist(),native=native.astype(int).tolist(),trace=seq,
        steps=len(seq),changes=changes,attempts=attempts,guards=guards,read=steps,rc=rc,setup=setup,
        objective= objtime,front=front,readsec=cpu()-tic,cpu=sec,wall=wall()-wc,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
