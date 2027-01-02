import hashlib, json, os, resource, time
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_text())
p=read('plan.json');s=read('status.json');expected=read('expected.json')
def h(a):return hashlib.sha256(np.array(a,dtype='<i8').tobytes()).hexdigest()
a=list(range(60000))
for i,z in enumerate(np.random.RandomState(5900).randint(0,2**32,59999,dtype=np.uint32)):
    j=i+int(z)%(60000-i);a[j],a[i]=a[i],a[j]
ids=a[5000:55000]
for seed,n in [(193,5120),(194,7168)]:
    omit=set(np.random.Generator(np.random.PCG64([seed,0])).choice(ids,n,replace=False))
    ids=[v for v in ids if v not in omit]
assert len(ids)==37712 and h(ids)==p['train']
seen=set()
assert len(p['units'])==24 and {tuple(u['token']) for u in p['units']}=={(194,1,i,t,l) for i in range(194001,194004) for t in (900,3600) for l in (0,5,10,15)}
for u in p['units']:
    batch=np.random.default_rng(u['token']).choice(ids,768,replace=False)
    assert h(batch)==u['ids'] and len(set(batch))==768
    seen.update(batch)
adj=np.random.default_rng([198,0]).choice([i for i in ids if i not in seen],512,replace=False)
assert len(seen)==14619 and len(set(adj))==512 and not seen.intersection(adj)
assert list(adj)==p['adj'] and h(adj)==p['adj_hash']
assert s['decision']=='STOP' and s['scored']==0 and s['historical']==s['parity']=='NOT_RUN'
assert set(s['missing'])==set(expected) and len(expected)==46
assert not (root/'gate.json').exists() and not (root/'units.json').exists()
print('PASS missing-input STOP only',time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

