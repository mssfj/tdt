from diag import *
rows=[{k:float(v) if v else None for k,v in r.items()} for r in csv.DictReader(open('rounds.csv'))]
out=[]
for t,k,dev,rho in sorted(set((r['t'],r['k'],r['s']<195100,r['rho']) for r in rows)):
    g=[r for r in rows if (r['t'],r['k'],r['s']<195100,r['rho'])==(t,k,dev,rho)]
    f=g[4::5]
    def avg(key,group):
        v=[r[key] for r in group if r[key]!=None]
        return np.mean(v) if v else None
    count=sum(int(r['barrier']) for r in f)
    ci=binomtest(count,len(f)).proportion_ci() if not dev else (None,None)
    a=dict(t=t,k=k,dev=dev,rho=rho,n=len(g),can=sum(r['imp']>0 for r in g),miss=sum(r['imp']>0 and not r['C1'] for r in g),
        maxR=max((r['R'] for r in g if r['R']!=None),default=None),zeroOnly=sum(r['R']==None for r in g),
        barrier=count if not dev else None,lo=ci[0],hi=ci[1],escaped=sum(r['escape']*r['barrier'] for r in f) if not dev else None)
    for key in ['move','examples','rms','C1','C2','zero','imp','R','Rimp','gap','selA','selQ','bestA','bestQ','localA','localQ']:a[key]=avg(key,g)
    for key in ['mainA','mainQ','onlyA','onlyQ']:a[key]=avg(key,f)
    for key in ['harmA','harmQ']:a[key]=sum(r[key] for r in g if r['C1'])
    a['changed']=sum(r['C1'] for r in g)
    out.append(a)
export('summary.csv',out)
print(time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
