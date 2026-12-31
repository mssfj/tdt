"""Offline audit. Run Python 3.11+ without -O, passing extracted archive directory."""
from pathlib import Path
import sys,json,hashlib,pickletools,zipfile
if not __debug__:raise ValueError()
root=Path(sys.argv[1])
def read(n):return json.loads((root/(n+'.json')).read_bytes())
def digest(x):return hashlib.sha256(x).hexdigest()
p,c,g,e,q=map(read,['plan','calibration','gates','environment','rental'])
assert p['N']==704 and p['calibration']==193099 and not e['smoke'] and len(e['work'])==24
assert len(set(p['D']+p['Q']))==5120 and len(p['D'])==4096
assert len(list(root.iterdir()))==17 and all(x.is_file() for x in root.iterdir())
f=read('fixture-cpu')
assert f==read('fixture-cuda') and len(f)==96
assert {(r['l'],r['old'],r['edge'][3]) for r in f}=={(l,a,b) for l in range(16) for a in [-1,0,1] for b in [-1,0,1] if a!=b}
st=g['stages']
assert [r['stage'] for r in st]==[0,10560,42240]
assert all(r['rb']==r['trials']==256 and r['r0']==16 for r in st)
a,b=g['totals']
assert all(abs(sum(r[k] for r in st)-v)<1e-9 for k,v in zip(['strict','lazy'],[a,b]))
assert 0<b<a and g['lazy'] and c['lazy']
i=cost=version=full=suffix=0
def cp(name):
    with zipfile.ZipFile(root/('cal-'+name+'.pt')) as z:
        assert z.testzip() is None
        get=lambda s:z.read('cal-'+name+'/'+s)
        codes=get('data/0'); scale=get('data/1')
        vals=[v for op,v,_ in pickletools.genops(get('data.pkl')) if op.name in ['BINUNICODE','BININT','BININT1','BININT2','BINFLOAT']]
        for k,v in dict(i=i,s=193099,train=p['train_sha'],digest=digest(codes+scale),cost=cost,version=version,full=full,suffix=suffix).items():
            assert vals[vals.index(k)+1]==v,(name,k)
        return bytearray(codes),scale
w,sc=cp('0')
assert len(w)==99954
with (root/'calibration.jsonl').open() as log:
    for line in log:
        z=json.loads(line)
        assert sorted(r['l'] for r in z['rows'])==list(range(16))
        for r in z['rows']:
            assert i==r['i'] and r['cost']>cost and r['policy']=='R0'
            cost=r['cost'];i+=1;full+=r['full'];suffix+=r['suffix']
            dg=lambda j:r['values'][str(j)]['dg']
            j=max(r['pick'],key=lambda j:(*dg(j),-j))
            assert j==r['leader'] and r['accept']==(dg(j)>[0,0])
            if r['accept']:
                assert r['change']==r['top'][r['pick'].index(j)]
                l,v,u,t=r['change']
                ix=(7290+(l-1)*6561+81*v if l else 90*v)+u
                assert l==r['l'] and w[ix]==r['old']%256 and t!=r['old']
                w[ix]=t%256;version+=1
            else:assert r['change'] is None
        assert z['i']==i and z['cost']==cost and z['digest']==digest(w+sc)
        if i in (10560,21120,42240):assert cp('switch' if i==21120 else str(i))==(w,sc)
assert i==c['steps']==84480 and cost==c['C'] and full==c['full'] and suffix==c['suffix']
assert cp('end')==cp('latest')==(w,sc)
assert read('status')=={'status':'INCONCLUSIVE','error':'RuntimeError'}
log=(root/'worker.log').read_text()
assert 'guard.release(C,elapsed)' in log and log.rstrip().endswith('RuntimeError: INCONCLUSIVE / HOLD: projected campaign exceeds budget')
assert not any((root/n).exists() for n in ['report.json','forecast.json','frozen.json'])
extra=24*max(c['wall'],cost)*1.1+q['diagnostic_seconds']
assert extra+q['transfer_delete_seconds']>108000
print('INCONCLUSIVE',i,version,digest(w+sc),extra)
