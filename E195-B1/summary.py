from run import *
from scipy.stats import beta
def ci(d):
    a=np.asarray(d,float)
    if not len(a):return None
    b=np.random.default_rng(19588).choice(a,(10000,len(a))).mean(1)
    return [a.mean(),*np.quantile(b,[.025,.975])]
def exact(d):
    # Bonferroni simultaneous Clopper-Pearson intervals for discordant cells
    n=len(d)
    if not n:return None
    def bounds(k):return [beta.ppf(.0125,k,n-k+1) if k else 0,beta.ppf(.9875,k+1,n-k) if k<n else 1]
    a,b=bounds(d.count(1));c,e=bounds(d.count(-1))
    return [a-e,b-c]
def analyze(t):
    rows=[json.load(open(f'raw/{t}-{s}.json')) for s in range(195100,195132)]
    res=dict(censored=sum(r['censored'] for r in rows))
    for k,key in enumerate(['normal','stop']):
        allc=[r['cohorts'][k] for r in rows if not k or not r['censored']]
        barrier=[a for a in allc if a['land']['barrier']]
        for label,group in [(key,allc),(key+'Barrier',barrier)]:
            d={'n':len(group)}
            res[label]=d
            if not group:continue
            def escape(a,m):return int(a['stay']['A']-a[m]['A']>1e-6*max(1,abs(a['stay']['A'])))
            for m in group[0]:
                if m=='land':continue
                v=dict(cpu=sum(a[m]['sec'] for a in group),escape=sum(escape(a,m) for a in group),gap=np.mean([a[m]['gap'] for a in group]))
                for l in 'AQ':
                    v[l]=ci([a['stay'][l]-a[m][l] for a in group])
                    v[l+'Diff']=ci([a[m][l]-a['main'][l] for a in group])
                delta=[escape(a,'main')-escape(a,m) for a in group]
                v.update(rateDiff=ci(delta),exact=exact(delta))
                if 'steps' in group[0][m]:
                    steps=[r for a in group for r in a[m]['steps']]
                    for f in ['bad','rms','after','moved','changed','Tsec']:v[f]=np.mean([r[f] for r in steps])
                    down=[r for r in steps if r['J'][0]>r['J'][-1]]
                    v['down']=len(down)
                    v['trueBetter']=sum(r['true']<r['J'][0] for r in down)
                if m=='random':v.update(k=sum(a[m]['k'] for a in group),attempt=sum(a[m]['attempt'] for a in group))
                d[m]=v
    res['gate1']='INCONCLUSIVE' if res['stopBarrier']['n']<10 else ('PASS' if all(res[k]['shuffle']['ADiff'][1]>0 for k in ['normal','stopBarrier']) else 'FAIL')
    res['Qpositive']=res['normal']['random']['QDiff'][1]>0
    return res
if __name__=='__main__':
    out=[analyze(t) for t in (0,1)]
    g1=all(d['gate1']=='PASS' for d in out)
    save('summary.json',dict(tasks=out,gate1=g1,gate2=g1 and all(d['Qpositive'] for d in out)))
    print('summary',cpu(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
