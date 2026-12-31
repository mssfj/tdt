"""Independent check of the published raw outputs. Standard library only."""
from report import *
import tarfile,hashlib
for path in ['main.tar.gz','heavy.tar.gz']:
    with tarfile.open(path) as t:
        for name in t.getnames():
            assert t.extractfile(name).read()==Path(name).read_bytes()
rows=read('main')+read('old')
heavy=[read('audit'+str(i)) for i in range(48)]+[read('oldheavy'+str(i)) for i in range(12)]
assert len({r['name'] for r in heavy})==60
for r in heavy:
    assert int(r['name'].split('-')[-1])<4
    assert len(r['oracle'])==2*r['physical']+64
    assert len(set(tuple(e[:3]) for e in r['edges']))==r['physical']+32
    for q in range(0,len(r['edges']),2):
        a,b=r['edges'][q:q+2]
        assert a[:3]==b[:3] and {a[3],b[3],r['old'][q]}=={-1,0,1}
    for method,e in r['extra'].items():
        assert len(e['pool'])==(8 if method in ['wide','directions'] else 4)
        q=min(e['pool'],key=lambda i:(r['ABC'][1][str(i)]['ce'],i))
        assert q==e['q'] and e['ok']==(r['ABC'][2][str(q)]['ce']<0)
    for v in r['oracle'].values():
        assert v['d']==v['wc']-v['cw']
assert all(r['mask']==0 for r in rows)
rr=[r for r in rows if stage(r)=='late']
assert sorted(set(r['name'].rsplit('-',1)[0] for r in rr))==['0-40','1-107','2-110']
def raw(a):
    ds=[0,0,0]
    ce=ok=0
    for r in rr:
        q,o=r['arms'][a]
        if o:
            v=r['D'][str(q)]
            ds[int(r['name'][0])]+=v['wc']-v['cw']
            ce+=v['ce']
            ok+=1
    return ds,ce,ok
base,c0,_=raw('0000')
assert base==[24,-23,7]
go=[]
for a in rr[0]['arms']:
    d,c,n=raw(a)
    u=[x-y for x,y in zip(d,base)]
    # 24 proposals over 4096 examples, per seed 8
    if sum(u)>=10 and sum(d)>=5 and c<0 and c<=c0 and n>=2 and sum(x>0 for x in u)>=2 and min(u)>=-3:go.append(a)
assert not go and read('result')['verdict']=='STOP'
print('PASS 120 main, 60 heavy, all original IDs, 16 arms, integer primary gate, STOP')

