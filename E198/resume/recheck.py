import json,csv,sys
from pathlib import Path
from collections import Counter
def read(p):return json.loads(Path(p).read_text())
out=Path(__file__).resolve().parent
logs=read('verified/audit/data.json')
records=read(out/'gate.json')
plan=read(out/'plan.json')
assert len(records)==24
def tied(v):return [i for i,x in enumerate(v) if x==min(v)]
def accepted(x):return bool(x and x[0]>x[1])
rows=[]
for u,r in zip(plan['units'],records,strict=True):
    assert all(r[k]==v for k,v in u.items())
    a,=[z['arms'][1] for z in logs if z['parent']=='F' and z['factor']=='equal_calls' and (z['seed'],z['at'],z['l'])==(r['seed'],r['at'],r['layer'])]
    assert a['ids']==u['ids'] and r['logged_q']==a['q']==tied(a['losses'])[0] and r['q']==tied(r['B'])[0]
    assert a['accept']==accepted(a['ev'])==r['logged_accept'] and r['accept']==accepted(r['G']) and r['fixed_accept']==accepted(r['fixed_G'])
    assert len(r['B'])==len(a['losses'])==7
    b=max(abs(x-y) for x,y in zip(r['B'],a['losses']))
    assert (a['ev'] is None)==(r['fixed_G'] is None)
    g=max((abs(x-y) for x,y in zip(r['fixed_G'] or [],a['ev'] or [],strict=True)),default=None)
    assert b==r['B_error'] and g==r['G_error']
    eq=tied(a['losses'])==tied(r['B'])
    assert eq==r['tie_match']
    assert r['passed']==(eq and b<=1e-6 and (g is None or g<=1e-6) and r['accept']==a['accept'] and (r['G'] is None)==(a['ev'] is None))
    rows.append(dict(seed=u['seed'],at=u['at'],layer=u['layer'],q_record=a['q'],q_cpu=r['q'],B_max=b,G_record_q_max=g,record_accept=int(a['accept']),cpu_accept=int(r['accept']),cpu_record_q_accept=int(r['fixed_accept']),tie_set_match=int(eq),passed=int(r['passed'])))
with (out/'units.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for t in [900,3600,None]:
    group=[r for r in rows if not t or r['at']==t]
    print(t,len(group),max(x['B_max'] for x in group),max(x['G_record_q_max'] or 0 for x in group))
    for label,fn in [('B_pass',lambda x:x['B_max']<=1e-6),('q_diff',lambda x:x['q_cpu']!=x['q_record']),('actual_G',lambda x:x['G_record_q_max']!=None),('G_pass',lambda x:x['G_record_q_max']!=None and x['G_record_q_max']<=1e-6),('accept_diff',lambda x:x['record_accept']!=x['cpu_accept']),('fixed_diff',lambda x:x['record_accept']!=x['cpu_record_q_accept']),('passed',lambda x:x['passed'])]:
        print(label,sum(map(fn,group)))
print('G native and extra pairs',sum(r['G'] is not None for r in records),sum(r['q']!=r['logged_q'] and r['fixed_G'] is not None for r in records))
assert read(out/'status.json')['decision']=='STOP' and not any(r['passed'] for r in rows)

