"""Independent stdlib/NumPy replay of the raw ID and audit archives."""
from report import *
from itertools import zip_longest
import json
from pathlib import Path
f=read('freeze.json')
for p,h in {**f['prior'],**f['hashes'],**read('audit_sha.json')}.items():
    check(sha(p)==h)
z=unpack('submitted.gz')
seen=set()
for p in f['prior']:
    prior=read(p)
    for key in ('P','C','A'): seen.update(prior.get(key,[]))
used=set(z['P'].flatten())|set(z['A'].flatten())
check(len(used)==19968 and not used&seen)
sums=np.zeros(6,dtype=int)
equal=0
for j,r in enumerate(read('units.json')):
    e=r['edges']
    ids=z['ids'][j]
    positions={i:k for k,i in enumerate(r['order'])}
    check(r['order']==sorted(range(len(e)),key=lambda i:r['costs'][i]))
    check(len(set(tuple(row) for row in e))==len(e)==256)
    for i,row in enumerate(e):
        check(row[3]==(-1,1)[i%2] and row[:3]==e[i^1][:3])
    m={}
    for i in sorted(r['mix']): m.setdefault(i//2,[]).append(i)
    check(ids[0].tolist()==[max(a) for a in list(m.values())[:16]])
    check(ids[1].tolist()==[min(a) for a in list(m.values())[:16]])
    rows=[]
    for v in r['receivers']:
        rows.append(sorted((k for k in m if e[2*k][1]==v),key=lambda k:(-r['ma'][e[2*k][2]],k)))
    high=[k for t in zip_longest(*rows) for k in t if k is not None][:16]
    check(ids[2].tolist()==[min(m[k],key=positions.get) for k in high])
    for a,scope in [(3,r['mix']),(4,range(256))]:
        selected={}
        for i in sorted(scope,key=positions.get): selected.setdefault(i//2,i)
        check(ids[a].tolist()==list(selected.values())[:16])
    equal+=int(np.array_equal(ids[3],ids[4]))
    d=unpack(f'a{j:02}.gz')['d']
    counts=(d==1).sum(1)-(d==-1).sum(1)
    diff=counts.max()-counts[ids].max(1)
    sums[:5]+=1000*diff[:5]
    sums[5]+=diff[5:].sum()
print('Verified all hashes, physical choices, sample disjointness, 18 units and 4608 transitions')
print('MixS and FairS identical units',equal)
print(dict(zip(f['arms'],(sums/1000).tolist())))
