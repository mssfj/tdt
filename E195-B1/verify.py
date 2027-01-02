from run import *
def compare(a,b):
    if isinstance(a,dict):
        for k in a:
            if k not in ['Tsec','true']:compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        for x,y in zip(a,b,strict=True):compare(x,y)
    else:np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
def check(t,s):
    root=f'raw/{t}-{s}'
    d=json.load(open(root+'.json'))
    raw=np.load(root+'.npz')
    teacher,st,e,emb,(x,y,_),(qx,qy,_)=data(t,s)
    for k,v in zip(['teacher','student','edges','emb','x','y','qx','qy'],[teacher,st,e,emb,x,y,qx,qy]):assert np.array_equal(raw[k],v)
    u,w,p=banks(st,e)
    def truth(x,y):
        h=np.maximum(0,np.round(np.einsum('bi,kji->kbj',x,u)*.5)).clip(max=127)
        for b in w:
            z=np.einsum('kbi,ji->kbj',h,b)*.5
            if t:
                a=z*.25
                yield (np.log(np.exp(a).sum(-1))-a[:,np.arange(len(y)),y]).mean(1)
            else:yield np.square(z-y).mean((1,2))
    m=np.stack(list(truth(x,y)),1)
    np.testing.assert_allclose(m,np.load(root+'.npy'),atol=1e-10,rtol=0)
    tail,path,c=direct(x,y,u,w,p,True)
    assert c==d['censored'] and path==d['path']
    for k,start in enumerate([p,tail]):
        a=d['cohorts'][k]
        i,j=start
        z=m[i,j];sc=max(1,z)
        barrier=z-min(m[i].min(),m[:,j].min())<=1e-9*sc and z-m.min()>1e-6*sc
        assert barrier==a['land']['barrier']
        for name,r in a.items():
            if name=='land':continue
            if name=='stay':out=start
            elif name=='bp':out=bp(x,y,st,e,u,w,start)
            elif name=='random':out=random_search(x,y,u,w,start,rng(t,s,20+k),0,r['k'])[0]
            elif name=='direct':
                out,path,_=direct(x,y,u,w,start)
                assert path==r['path']
            else:
                out,logs=aux(x,y,u,w,start,d['rho'],rng(t,s,10+k),name)
                compare(logs,r['steps'])
                for b in r['steps']:compare(m[tuple(b['p'])],b['true'])
            assert list(out)==r['p']
            compare([m[out],m[out]-m.min()],[r['A'],r['gap']])
            z=np.maximum(0,np.rint(qx@u[out[0]].T*.5)).clip(max=127)@w[out[1]].T*.5
            val=-np.log(softmax(z/4,axis=1)[np.arange(len(qy)),qy]).mean() if t else np.square(qy-z).mean()
            compare(val,r['Q'])
for t in [0,1]:
    for s in [*range(195000,195004),*range(195100,195132)]:check(t,s)
print('PASS 72 generated datasets, all 472392 oracle entries, all methods replay and Q',cpu(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
