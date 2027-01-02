from model import H,L,banks,target,pick
import numpy as np,json,sys,time,resource,csv
from pathlib import Path
from scipy.stats import binomtest
RHO=[.001,.01,.1,1.]
def close(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
def run(t,s,k,rho):
    prefix=f'b1/raw/{t}-{s}'
    raw=json.load(open(prefix+'.json'))
    cohort=raw['cohorts'][k]
    f=np.load(prefix+'.npz')
    x,y,qx,qy=[f[a] for a in ['x','y','qx','qy']]
    u,w,p=banks(f['student'],f['edges'])
    i0,j0=cohort['stay']['p']
    assert (i0,j0)==(tuple(raw['path'][-1]) if k else p)
    m=np.load(prefix+'.npy')
    h=H(x,u)
    def q(a,b):return L(H(qx,u[a]),w[b],qy)
    a0=m[i0,j0];q0=q(i0,j0)
    close([a0,q0],[cohort['stay']['A'],cohort['stay']['Q']])
    scale=max(1,a0)
    barrier=a0-min(m[i0].min(),m[:,j0].min())<=1e-9*scale and a0-m.min()>1e-6*scale
    assert barrier==cohort['land']['barrier']
    i,j,b=i0,j0,j0
    for step in range(5):
        v,base,lv=target(h[i],w[j],y,rho)
        close(base,m[i,j])
        r=v-h[i]
        d=h-h[i]
        norm=(d*d).sum((1,2));dot=(d*r).sum((1,2))
        scores=((d-r)**2).sum((1,2))
        assert np.array_equal(scores-scores[i],norm-2*dot)
        a=pick(scores,i)
        c=pick(L(v,w,y),j)
        vb=target(h[i0],w[b],y,rho)[0]
        b=pick(L(vb,w,y),b)
        if t and rho==1:assert not r.any() and 2*(.5/4)<rho/2
        if s>=195100 or rho==.001:
            saved=cohort['main']['steps'][step]
            assert [a,c]==saved['p']
            close([base,lv+rho*scores[i]/256,lv+rho*scores[a]/256,L(v,w[c],y)+rho*scores[a]/256],saved['J'])
            close([m[a,c],np.sqrt(scores[i]/1024),np.sqrt(scores[a]/1024)],[saved['true'],saved['rms'],saved['after']])
        gain=base-m[:,j]
        nz=norm>0
        imp=gain>1e-6*max(1,base)
        def ratio(mask):return max(2*dot[mask]/norm[mask],default=None)
        R=ratio(nz);Ri=ratio(imp&nz)
        assert (a!=i)==bool((2*dot>norm).any())
        best=pick(m[:,j],i)
        qbase=q(i,j);qs=q(a,j);qb=q(best,j);qend=q(a,c)
        row=dict(t=t,s=s,k=k,rho=rho,step=step+1,i=i,j=j,a=a,c=c,b=b,best=best,
            move=np.mean(r!=0),examples=np.mean((r!=0).any(1)),rms=np.sqrt((r*r).mean()),
            C1=int(i!=a),C2=int(j!=c),zero=sum(~nz),imp=sum(imp),R=R,Rimp=Ri,
            gap=None if Ri is None else R-Ri,baseA=base,baseQ=qbase,selA=gain[a],selQ=qbase-qs,
            harmA=int(-gain[a]>1e-6*max(1,base)),harmQ=int(qs-qbase>1e-6*max(1,qbase)),
            bestA=gain[best],bestQ=qbase-qb,mainA=a0-m[a,c],mainQ=q0-qend,
            onlyA=a0-m[i0,b],onlyQ=q0-q(i0,b),localA=m[i,c]-m[a,c],localQ=q(i,c)-qend,
            barrier=int(barrier),escape=int(a0-m[a,c]>1e-6*scale))
        yield row,np.stack([norm,dot,gain])
        i,j=a,c
    if s<195100:close(row['mainA'],raw['tune'][RHO.index(rho)])
    if s>=195100 or rho==.001:
        assert [i,j]==cohort['main']['p']
        close([m[i,j],qend],[cohort['main']['A'],cohort['main']['Q']])
def jobs():
    for t in [0,1]:
        for s in range(195000,195004):
            for r in RHO:yield t,s,0,r
        for s in range(195100,195132):
            for k in [0,1]:yield t,s,k,1.
def export(fn,rows):
    with open(fn,'x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    if sys.argv[1]=='blind':
        for t in [0,1]:list(run(t,195000,0,.001))
        estimate=600+time.process_time()*400
        Path('budget.txt').write_text(str(estimate))
        print('estimate',estimate)
    else:
        assert sys.argv[1]=='audit' and float(Path('budget.txt').read_text())<7200
        rows,arr=zip(*(item for args in jobs() for item in run(*args)))
        assert len(rows)==800
        export('rounds.csv',rows)
        np.save('candidates.npy',arr)
        print('PASS 800 rounds, 64800 candidate records, 640 confirm + 40 dev saved steps, 32 tune gains')
    print(time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
