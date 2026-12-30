"""CPU only. Two separate phases with immutable draw hashes."""
from pathlib import Path
import sys, hashlib, itertools, json, gzip, io, csv, platform
import numpy as np

ROOT=Path('../E169-selection-20261230/results')
OLD=Path('../E170-receiver-allocation-20261230')
UNITS=[f'{s}-0-{l}' for s in ('initial','middle','late') for l in (1,7,13)]
ARMS='IDminus IDplus IDscore IDuniform Uminus Uniform Receiver Within Both Balanced S64 R64 FairS'.split()

def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o): Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def check(ok,msg):
    if not ok: raise ValueError('HOLD '+msg)

def source():
    p=OLD/'digests.json'
    check(sha(p)=='90491dea38196062ccdc89b383378e82c1f2868b775f6f528beb00da6d858a5e','manifest')
    return read(p)

def pairs(ids):
    d={}
    for i in ids: d.setdefault(i//2,[]).append(i)
    return {k:sorted(v) for k,v in sorted(d.items())}

def cycle(rows):
    return [v for t in itertools.zip_longest(*rows) for v in t if v is not None]

def generate(f,j):
    edges=f['edges']
    order=f['order']
    n=len(edges)
    check(n==256 and sorted(order)==list(range(n)),'order')
    for i in range(0,n,2):
        a,b=edges[i:i+2]
        check(a[:3]==b[:3] and (a[3],b[3])==(-1,1),'pair')
    check(len({tuple(x[:3]) for x in edges})==128,'physical edges')
    mix=f['subsets']['random']
    expected=list(dict.fromkeys(order[:64]+np.random.default_rng(f['seed']+2).permutation(n).tolist()))[:128]
    check(mix==expected and mix[:64]==f['subsets']['s64'],'origin')
    m=pairs(mix)
    keys=list(m)
    fixed=keys[:16]
    rank={v:i for i,v in enumerate(order)}
    fair=sorted(pairs(order),key=lambda k:min(rank[i] for i in (2*k,2*k+1)))[:16]
    rows=[[i for i in range(128) if edges[2*i][1]==v] for v in f['receivers']]
    check(cycle(rows)==list(range(128)),'original cycle')
    def neg(seq): return [m[i][0] for i in seq if i in m][:16]
    def part(ids): return [x[0] for x in pairs(ids).values()][:16]
    g=np.random.default_rng(1710000+j)
    def signs(seq): return [m[i][int(g.integers(len(m[i])))] for i in seq]
    const=[neg(fixed),[m[i][-1] for i in fixed],[min(m[i],key=rank.get) for i in fixed]]
    end=[part(mix[:64]),part(mix[64:]),[min([2*i,2*i+1],key=rank.get) for i in fair]]
    check(all(len(x)==16 for x in const+end),'capacity')
    out=[]
    for _ in range(1000):
        same=signs(fixed)
        u=g.choice(keys,16,replace=False).tolist()
        uniform=signs(u)
        perm=g.permutation(len(rows))
        shuffled=[g.permutation(row).tolist() for row in rows]
        ordered=[shuffled[i] for i in perm]
        balanced=[[k for k in row if k in m] for row in ordered]
        out.append(const+[same,neg(u),uniform,neg(cycle([rows[i] for i in perm])),
                          neg(cycle(shuffled)),neg(cycle(ordered)),neg(cycle(balanced))]+end)
    a=np.array(out,dtype=np.uint8)
    check(a.shape==(1000,len(ARMS),16) and (np.diff(np.sort(a//2,axis=2),axis=2)>0).all(),'duplicates')
    for i,pool in enumerate([mix]*10+[mix[:64],mix[64:],order]):
        check(np.isin(a[:,i],pool).all(),'out of pool')
    return a,dict(pool_edges=len(m),both=sum(len(v)==2 for v in m.values()),
                  fixed_flippable=sum(len(m[k])==2 for k in fixed),
                  fixed_single=sum(len(m[k])==1 for k in fixed),
                  fixed_negative=sum(i%2==0 for i in const[0]),
                  plus_only=sum(v[0]%2 for v in m.values()),
                  minus_only=sum(len(v)==1 and v[0]%2==0 for v in m.values()))

def freeze():
    check(not Path('freeze.json').exists(),'already frozen')
    inputs=source()
    draws=[]
    coverage={}
    for j,u in enumerate(UNITS):
        path=ROOT/u/'frozen.json'
        check(sha(path)==inputs[u]['frozen.json'],u)
        a,coverage[u]=generate(read(path),j)
        draws.append(a)
    buf=io.BytesIO()
    np.save(buf,np.stack(draws),allow_pickle=False)
    Path('ids.npy.gz').write_bytes(gzip.compress(buf.getvalue(),mtime=0))
    dump('coverage.json',coverage)
    dump('freeze.json',dict(units=UNITS,arms=ARMS,numpy=np.__version__,python=platform.python_version(),
         hashes={p:sha(p) for p in ['ids.npy.gz','coverage.json','run.py','PROTOCOL.md']},inputs=inputs))
    print('Frozen',sha('ids.npy.gz'))

def gate(v):
    main=v[0]
    u=v[5]
    s=v[-1]
    return dict(uniform=bool(main.sum()<u.sum()),fair15=bool(s.sum()>0 and 100*main.sum()<=85*s.sum()),
                later=bool(main[3:].sum()<=u[3:].sum()))

def evaluate():
    manifest=read('freeze.json')
    check(manifest['inputs']==source() and manifest['arms']==ARMS and manifest['units']==UNITS,'freeze')
    for p,h in manifest['hashes'].items(): check(sha(p)==h,p)
    ids=np.load(io.BytesIO(gzip.decompress(Path('ids.npy.gz').read_bytes())),allow_pickle=False)
    archive=OLD/'draws.json.gz'
    raw=gzip.decompress(archive.read_bytes()) if archive.exists() else (OLD/'draws.json').read_bytes()
    check(hashlib.sha256(raw).hexdigest()==read(OLD/'freeze.json')['draws'],'E170 freeze')
    old=json.loads(raw)
    losses=[]
    for j,u in enumerate(UNITS):
        for p in ('A.npy','oracle.json'):
            check(sha(ROOT/u/p)==manifest['inputs'][u][p],p)
        a=np.load(ROOT/u/'A.npy',allow_pickle=False)
        check(a.shape==(256,1024) and np.isin(a,[-1,0,1]).all(),'missing A')
        gain=a.sum(1)
        check(gain.tolist()==read(ROOT/u/'oracle.json')['A'],'oracle')
        for k,m in [(0,'mixed'),(-1,'fair')]:
            check((ids[j,:,k]==old[u][m][0]).all(),m)
        losses.append(gain.max()-gain[ids[j]].max(-1))
    x=np.stack(losses,axis=2)
    check((x[:,0].sum(1)==4).all(),'baseline')
    np.save('loss.npy',x,allow_pickle=False)
    total=x.sum(2)
    ref=total[:,5]
    rules=gate(x.sum(0))
    status='PASS' if all(rules.values()) else 'STOP'
    dump('gate.json',dict(verdict=status,rules=rules,observed=9*256,missing=0))
    lines=['# E171 CPU '+status,'','既知seed0の探索。Aは2304/2304遷移で観測。値は取り逃し合計の反復平均。差は各方式−Uniform。','','|方式|初期|中後期|全体|差|','|---|---:|---:|---:|---:|']
    with open('summary.csv','w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['name',*UNITS,'initial','later','sum','delta_U','delta_ID','sd','q05','q50','q95','dU05','dU50','dU95'])
        for k,m in enumerate(ARMS):
            means=x[:,k].mean(0)
            t=total[:,k]
            d=t-ref
            r=[means[:3].sum(),means[3:].sum(),t.mean(),d.mean()]
            w.writerow([m,*means,*r,(t-total[:,0]).mean(),t.std(),*np.quantile(t,[.05,.5,.95]),*np.quantile(d,[.05,.5,.95])])
            lines.append('|'+m+'|'+'|'.join(f'{a:.3f}' for a in r)+'|')
    lines+=['',str(rules),'','既存E170の混成IDとfair Sを全提出で照合。独立確認・学習・GPU実行なし。']
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')
    print(*lines,sep='\n')

if __name__=='__main__':
    {'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
