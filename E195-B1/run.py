from model import *
import sys,resource,json,hashlib
from pathlib import Path
def save(name,d):
    with open(name,'x') as f:json.dump(d,f,allow_nan=False,default=lambda a:a.item())
def fixture():
    for t in range(2):
        _,st,e,_,(x,y,_),_=data(t,194999)
        u,w,p=banks(st,e)
        x=x[:7];y=y[:7]
        for h in [H(x,u),x@u.transpose(0,2,1)/2]:
            v=h[0]+1
            a=((h-v)**2).sum(2).mean(1)*.05
            b=L(v,w,y)
            joint=np.array([[.05*((r-v)**2).sum()/7+L(v,q,y) for q in w] for r in h])
            np.testing.assert_allclose(joint,a[:,None]+b)
            assert abs(joint.min()-a.min()-b.min())<1e-10
        m=oracle(x,y,u,w)
        for i in range(81):
            for j in range(81):
                assert abs(m[i,j]-L(H(x,u[i]),w[j],y))<1e-10
        for method in ('main','shuffle','group'):
            aux(x,y,u,w,p,.1,rng(t,194999,8),method)
    print('PASS linear/A8 separation, full oracle, J, legal grouping',np.__version__)
def one(t,s,rho,dev=False):
    tic=cpu()
    teacher,st,e,emb,(x,y,prob),(qx,qy,qp)=data(t,s)
    u,w,p=banks(st,e)
    root=f'raw/{t}-{s}'
    np.savez(root+'.npz',teacher=teacher,student=st,edges=e,emb=emb,x=x,y=y,qx=qx,qy=qy)
    d=dict(t=t,s=s,init=cpu()-tic,rho=rho)
    if t:
        d['sat']=[[-(a*np.log(a)).sum(1).mean(),np.mean(a.max(1)>.999)] for a in [prob,qp]]
        if dev:assert all(.1<=a<=np.log(8)+1e-12 and b<.1 for a,b in d['sat'])
    if dev:
        d['tune']=[]
        for r in R:
            (i,j),_=aux(x,y,u,w,p,r,None,'main')
            d['tune'].append(L(H(x,u[p[0]]),w[p[1]],y)-L(H(x,u[i]),w[j],y))
    tic=cpu()
    tail,path,cens=direct(x,y,u,w,p,True)
    d.update(stopcpu=cpu()-tic,path=path,censored=cens)
    cohorts=[]
    for k,start in enumerate([p,tail]):
        alg={}
        for name in ['stay','main','shuffle','group','direct','random','bp']:
            tic=cpu()
            U,W,_=banks(st,e)
            info={}
            if name=='stay':out=start
            elif name=='direct':out,info['path'],_=direct(x,y,U,W,start)
            elif name=='random':
                g=rng(t,s,20+k)
                out,info['k'],info['attempt']=random_search(x,y,U,W,start,g,alg['main']['sec']-(cpu()-tic))
            elif name=='bp':out=bp(x,y,st,e,U,W,start)
            else:out,info['steps']=aux(x,y,U,W,start,rho,rng(t,s,10+k),name)
            info.update(sec=cpu()-tic,p=out)
            alg[name]=info
        cohorts.append(alg)
    # All final states fixed before any audit.
    tic=cpu()
    m=oracle(x,y,u,w)
    np.save(root+'.npy',m)
    d['oraclecpu']=cpu()-tic
    tic=cpu()
    for alg in cohorts:
        i,j=alg['stay']['p']
        l=m[i,j];sc=max(1,abs(l))
        side=l-min(m[i].min(),m[:,j].min())
        for name,r in alg.items():
            a,b=r['p']
            r.update(A=m[a,b],Q=L(H(qx,u[a]),w[b],qy),gap=m[a,b]-m.min())
            for step in r.get('steps',[]):step['true']=m[tuple(step['p'])]
        alg['land']=dict(side=side,joint=l-m.min(),barrier=side<=1e-9*sc and l-m.min()>1e-6*sc)
    d.update(auditcpu=cpu()-tic,cohorts=cohorts,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(root+'.json',d)
    return d
R=[.001,.01,.1,1.]
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='fixture':fixture()
    elif mode=='dev':
        Path('raw').mkdir()
        result=[]
        for t in [0,1]:
            gains=np.mean([one(t,s,.001,True)['tune'] for s in range(195000,195004)],0)
            result.append(dict(gains=gains.tolist(),rho=R[max(range(4),key=lambda i:(gains[i],i))]))
        cap=600+cpu()*40
        save('lock.json',dict(tasks=result,estimate=cap))
        print(result,cap)
    elif mode=='confirm':
        d=json.load(open('lock.json'))
        assert d['estimate']<7200
        for t in [0,1]:
            for s in range(195100,195132):
                one(t,s,d['tasks'][t]['rho'])
                print(t,s,cpu())
    print(mode,cpu(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
