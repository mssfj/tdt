"""Check saved tables without executing model code."""
import csv,statistics,math,time
from scipy.stats import beta
def read(path):return list(csv.DictReader(open(path)))
rows=read('rounds.csv')
summary=read('summary.csv')
assert len(summary)==12 and len(rows)==800
keys=set()
for a in summary:
    t,k=int(float(a['t'])),int(float(a['k']))
    dev=a['dev']=='True'
    g=[r for r in rows if int(r['t'])==t and int(r['k'])==k and (int(r['s'])<195100)==dev and r['rho']==a['rho']]
    seeds=range(195000,195004) if dev else range(195100,195132)
    assert {(int(r['s']),int(r['step'])) for r in g}=={(s,j) for s in seeds for j in range(1,6)}
    for r in g:
        keys.add(tuple(r[x] for x in ['t','s','k','rho','step']))
        assert r['i']==r['a'] and r['b']==r['c'] and float(r['R'])<1
        assert all(float(r[x])==0 for x in ('selA','selQ','localA','localQ','harmA','harmQ'))
        assert r['mainA']==r['onlyA'] and r['mainQ']==r['onlyQ']
    end=[r for r in g if r['step']=='5']
    n=sum(int(r['barrier']) for r in end)
    if not dev:
        assert int(a['barrier'])==n and float(a['escaped'])==0
        for key,v in [('lo',beta.ppf(.025,n,33-n) if n else 0),('hi',beta.ppf(.975,n+1,32-n))]:
            assert abs(float(a[key])-v)<1e-10
    assert int(a['can'])==int(a['miss'])==sum(int(r['imp'])>0 for r in g)
    for key in list(a)[13:32]:
        vals=[float(r[key]) for r in (end if key.startswith(('main','only')) else g) if r[key]]
        assert (not a[key] and not vals) or abs(statistics.mean(vals)-float(a[key]))<1e-10
assert len(keys)==800
print('PASS 12 groups, 800 unique keys, means, C2-only identities and exact intervals',time.process_time())
