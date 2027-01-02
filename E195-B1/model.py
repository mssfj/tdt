import numpy as np,itertools,time
from scipy.special import softmax,logsumexp
cpu=time.process_time
S=np.array(list(itertools.product((-1.,0.,1.),repeat=4)))
def rng(task,s,k):return np.random.default_rng([195,1,task,s,k])
def H(x,w):return np.clip(np.rint(x@w.swapaxes(-2,-1)/2),0,127)
def Z(h,w):return h@w.swapaxes(-2,-1)/2
def loss(z,y):
    if y.ndim==2:return ((z-y)**2).mean(-1)
    a=z/4
    return logsumexp(a,axis=-1)-a[...,np.arange(len(y)),y]
def L(h,w,y):return loss(Z(h,w),y).mean(-1)
def data(t,s):
    teacher,student=[rng(t,s,k).integers(-1,2,(2,8,8)).astype(float) for k in (0,1)]
    edges=np.stack([rng(t,s,k).choice(64,4,False) for k in (2,3)])
    emb=np.random.default_rng(19516).integers(-4,5,(8,4))
    def sample(n,k):
        g=rng(t,s,k)
        if not t:
            x=g.integers(-4,5,(n,8)).astype(float)
            return x,Z(H(x,teacher[0]),teacher[1]),np.empty(0)
        u=rng(t,s,k+1)
        ctx=g.integers(8,size=(n//16,2))
        out=[]
        for _ in range(16):
            x=emb[ctx].reshape(-1,8).astype(float)
            p=softmax(Z(H(x,teacher[0]),teacher[1])/4,axis=1)
            y=(u.random((len(x),1))>p.cumsum(1)).sum(1)
            out.append((x,y,p))
            ctx=np.stack([ctx[:,1],y],1)
        return tuple(np.concatenate(v) for v in zip(*out))
    return teacher,student,edges,emb,sample(128,4),sample(1024,6)
def banks(student,edges):
    mats=[];idx=[]
    for w,e in zip(student,edges):
        a=np.tile(w,(81,1,1))
        a.reshape(81,-1)[:,e]=S
        mats.append(a)
        idx.append(int(np.flatnonzero((S==w.flat[e]).all(1))[0]))
    return (*mats,tuple(idx))
def pick(scores,i):
    return i if scores[i]==scores.min() else int(scores.argmin())
def project(features,bank,target,i):
    scores=((H(features,bank)-target)**2).sum(2).mean(1)
    j=pick(scores,i)
    return j,scores[i],scores[j]
def derange(g,n):
    while True:
        p=g.permutation(n)
        if (p!=np.arange(n)).all():return p
def perm(h,d,g,method):
    if method=='main':return h+d,0.
    if method=='shuffle':return h+d[derange(g,len(h))],1.
    v=d.copy();m=0
    for j in range(8):
        for code in np.unique(h[:,j]):
            ix=np.flatnonzero(h[:,j]==code)
            if len(ix)>1:
                v[ix,j]=d[ix[derange(g,len(ix))],j]
                m+=len(ix)
    return h+v,m/h.size
def target(h,w,y,rho):
    v=h.copy()
    l=loss(Z(v,w),y)
    start=l.mean()
    for j in range(8):
        a=v.copy();b=v.copy()
        a[:,j]-=1;b[:,j]+=1
        scores=np.stack([l,loss(Z(a,w),y),loss(Z(b,w),y)])
        penal=scores.copy()
        penal[1:]+=rho/2
        penal[1,a[:,j]<0]=np.inf
        penal[2,b[:,j]>127]=np.inf
        r=penal.argmin(0)
        assert (penal.min(0)<=l).all()
        v[:,j]+=(r==2).astype(float)-(r==1)
        l=scores[r,np.arange(len(y))]
    return v,start,l.mean()
def aux(x,y,u,w,p,rho,g,method):
    i,j=p
    logs=[]
    for _ in range(5):
        tic=cpu()
        h=H(x,u[i])
        v,base,lv=target(h,w[j],y,rho)
        d=v-h
        z,m=perm(h,d,g,method)
        ts=cpu()-tic
        bad=np.mean((z<0)|(z>127))
        if method!='shuffle':assert not bad
        i,a,b=project(x,u,z,i)
        val=L(v,w,y)
        j=pick(val,j)
        js=[base,lv+rho*a/2,lv+rho*b/2,val[j]+rho*b/2]
        assert np.max(np.diff(js))<=1e-11
        logs.append(dict(p=[i,j],J=js,bad=bad,moved=m,changed=np.mean(z!=v),
                         rms=np.sqrt(a/8),after=np.sqrt(b/8),Tsec=ts))
    return (i,j),logs
def direct(x,y,u,w,p,stop=False):
    i,j=p;logs=[]
    for _ in range(50 if stop else 5):
        old=(i,j)
        v=L(H(x,u),w[j],y)
        i=pick(v,i)
        a=L(H(x,u[i]),w,y)
        j=pick(a,j)
        logs.append([i,j])
        if stop and old==(i,j):return (i,j),logs,False
    return (i,j),logs,stop
def random_search(x,y,u,w,p,g,budget,replay=None):
    tic=cpu()
    best=L(H(x,u[p[0]]),w[p[1]],y)
    ids=g.permutation(6561)
    ids=ids[ids!=81*p[0]+p[1]]
    k=0;out=p;attempt=0
    while k<len(ids) and (cpu()-tic<budget if replay is None else k<replay):
        ix=ids[k:k+16]
        attempt+=len(ix)
        v=L(H(x,u[ix//81]),w[ix%81],y)
        b=v.argmin()
        if replay is None and cpu()-tic>budget:break
        if v[b]<best:
            best=v[b];out=tuple(map(int,divmod(ix[b],81)))
        k+=len(ix)
    return out,k,attempt
def bp(x,y,student,edges,u,w,p):
    latent=np.stack([u[p[0]],w[p[1]]])
    mask=np.zeros_like(student)
    for a,e in zip(mask,edges):a.flat[e]=1
    m=0;v=0
    for k in range(1,101):
        a,b=latent.round()
        h=H(x,a);z=Z(h,b)
        if y.ndim==2:dz=2*(z-y)/z.size
        else:
            dz=softmax(z/4,axis=1)
            dz[np.arange(len(x)),y]-=1
            dz/=4*len(x)
        r=x@a.T/2
        grad=mask*np.stack([((dz@b/2)*((r>0)&(r<127))).T@x/2,dz.T@h/2])
        m=.9*m+.1*grad;v=.999*v+.001*grad**2
        latent=np.clip(latent-.05*(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8),-1,1)
    return tuple(int(np.where((bank==a).all((1,2)))[0][0]) for bank,a in zip([u,w],latent.round()))
def oracle(x,y,u,w):
    return np.stack([L(h,w,y) for h in H(x,u)])
