from run import *
import csv
summary=json.load(open('summary.json'))
def export(name,rows):
    with open(name,'x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
values=[];cost=[]
for path in sorted(Path('raw').glob('*.json')):
    d=json.load(open(path))
    t,s=d['t'],d['s']
    cost.append(dict(t=t,s=s,init=d['init'],stop=d['stopcpu'],rounds=len(d['path']),oracle=d['oraclecpu'],audit=d['auditcpu'],peak=d['rss'],sat=d.get('sat')))
    for k,a in enumerate(d['cohorts']):
        for name,r in a.items():
            if name=='land':continue
            steps=r.get('steps',[])
            count=r.get('attempt',0)+1
            f1,f2={'stay':(0,0),'direct':(410,810),'random':(count,count),'bp':(100,100)}.get(name,(410,490))
            def mean(field):return np.mean([b[field] for b in steps]) if steps else ''
            values.append(dict(t=t,s=s,k=k,method=name,censored=d['censored'],barrier=a['land']['barrier'],joint=a['land']['joint'],side=a['land']['side'],A=a['stay']['A']-r['A'],Q=a['stay']['Q']-r['Q'],escape=int(a['stay']['A']-r['A']>1e-6*max(1,a['stay']['A'])),gap=r['gap'],i=r['p'][0],j=r['p'][1],cpu=r['sec'],F1=f1,F2=f2,examples=128*(f1+f2),completed=r.get('k',''),bad=mean('bad'),moved=mean('moved'),changed=mean('changed'),rms=mean('rms'),after=mean('after'),Tcpu=sum(b['Tsec'] for b in steps)))
export('cost.csv',cost)
for t in [0,1]:
    export(f'seeds{t}.csv',[r for r in values if r['t']==t])
    for k in [0,1]:
        for barrier in [False,True]:
            label=['normal','stop'][k]+('Barrier' if barrier else '')
            group=summary['tasks'][t][label]
            rows=[r for r in values if r['t']==t and r['s']>=195100 and r['k']==k and not(k and r['censored']) and (not barrier or r['barrier'])]
            n=len(rows)//7
            assert n==group['n']
            if not n:continue
            idx=np.random.default_rng(19588).integers(n,size=(10000,n))
            for m in set(r['method'] for r in rows):
                for field in ['A','Q','escape']:
                    def col(method):return np.array([r[field] for r in rows if r['method']==method])
                    delta=col('main')-col(m)
                    boot=np.sort(delta[idx].sum(1)/n)
                    v=[delta.sum()/n,.025*boot[249]+.975*boot[250],.975*boot[9749]+.025*boot[9750]]
                    np.testing.assert_allclose(v,group[m]['rateDiff' if field=='escape' else field+'Diff'],atol=1e-12)
print('PASS paired means and bootstrap intervals',cpu())
