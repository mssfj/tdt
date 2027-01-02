import numpy as np,json,csv,itertools,time,resource
from scipy.special import softmax
rows=list(csv.DictReader(open('rounds.csv')))
cand=np.load('candidates.npy')
def same(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
def loss(z,y):
    if y.ndim==2:return np.square(z-y).mean(-1)
    return -np.log(softmax(z/4,axis=-1)[...,np.arange(len(y)),y])
for n,row in enumerate(rows):
    v={k:float(z) if z else None for k,z in row.items()}
    t,s,k=map(int,[v['t'],v['s'],v['k']])
    if n%5==0:
        root=f'b1/raw/{t}-{s}'
        f=np.load(root+'.npz')
        x,y,qx,qy=[f[key] for key in ('x','y','qx','qy')]
        banks=[]
        for mat,e in zip(f['student'],f['edges']):
            a=np.tile(mat,(81,1,1))
            for l,p in enumerate(itertools.product([-1,0,1],repeat=4)):a[l].flat[e]=p
            banks.append(a)
        u,w=banks
        h=np.maximum(0,np.rint(np.einsum('bi,kji->kbj',x,u)/2)).clip(max=127)
        i,j=json.load(open(root+'.json'))['cohorts'][k]['stay']['p']
        i0,b=i,j
        def A(i,j):return loss(h[i]@w[j].T/2,y).mean()
        def Q(i,j):return loss(np.rint(np.maximum(0,qx@u[i].T/2)).clip(max=127)@w[j].T/2,qy).mean()
        a0,q0=A(i,j),Q(i,j)
        m=np.load(root+'.npy')
        eps=max(1,a0)
        assert int(v['barrier'])==int(max(a0-m[i].min(),a0-m[:,j].min())<=eps*1e-9 and a0-m.min()>eps*1e-6)
    def replay(i,j):
        z=h[i]@w[j].T/2
        r=np.zeros_like(h[i])
        for l in range(8):
            delta=np.array([0,-1,1])
            vals=z+delta[:,None,None]*w[j,:,l]/2
            scores=loss(vals,y)+v['rho']/2*delta[:,None]**2
            scores[1,h[i,:,l]==0]=np.inf
            scores[2,h[i,:,l]==127]=np.inf
            ix=scores.argmin(0)
            r[:,l]=delta[ix];z=vals[ix,np.arange(len(y))]
        values=loss((h[i]+r)@w.transpose(0,2,1)/2,y).mean(1)
        return r,j if values[j]==values.min() else int(values.argmin())
    r,c=replay(i,j)
    _,b=replay(i0,b)
    dist=np.square(h-(h[i]+r)).sum((1,2))
    a=i if dist[i]==dist.min() else int(dist.argmin())
    assert [i,j,a,c,b]==[v[key] for key in ['i','j','a','c','b']]
    d=(h-h[i]).reshape(81,-1)
    norm=np.einsum('ij,ij->i',d,d)
    g=A(i,j)-loss(h@w[j].T/2,y).mean(1)
    same(cand[n],[norm,d@r.ravel(),g])
    imp=g>1e-6*max(1,A(i,j))
    for key,mask in [('R',norm>0),('Rimp',(norm>0)&imp)]:
        if mask.any():same(v[key],max(1+(dist[i]-dist[mask])/norm[mask]))
        else:assert v[key] is None
    best=int(v['best'])
    same([v[z] for z in ['imp','zero','move','examples','rms','selA','selQ','bestA','bestQ','mainA','mainQ','onlyA','onlyQ','localA','localQ']],
         [imp.sum(),(norm==0).sum(),np.mean(r!=0),np.mean(r.any(1)),np.sqrt(np.mean(r*r)),g[a],Q(i,j)-Q(a,j),max(g),Q(i,j)-Q(best,j),a0-A(a,c),q0-Q(a,c),a0-A(i0,b),q0-Q(i0,b),A(i,c)-A(a,c),Q(i,c)-Q(a,c)])
    same(g[best],max(g))
    i,j=a,c
print('PASS 800 logit-increment replays, 64800 direct candidate checks, fixed and cumulative contrasts',time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
