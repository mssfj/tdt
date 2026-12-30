from pathlib import Path
import csv,io,gzip,sys
import numpy as np
E=Path('../E171-order-20261230')
sys.path.insert(0,str(E))
from run import UNITS,ROOT,read,sha,dump,check,pairs,cycle,source

names='HighS HighMinus HighPlus HighRandom LowS InputS LocalIDS WithinS IDminus IDplus IDscore Uniform FairS'.split()
def choose(f,feat,j):
    m=pairs(f['subsets']['random'])
    rows=[[k for k in m if f['edges'][2*k][1]==v] for v in f['receivers']]
    rank={i:r for r,i in enumerate(f['order'])}
    def ix(k): return f['edges'][2*k][2]
    def strength(k): return feat['ma'][ix(k)]
    def take(key): return cycle([sorted(row,key=key) for row in rows])[:16]
    def s(keys): return [min(m[k],key=rank.get) for k in keys]
    hi=take(lambda k:-strength(k))
    lo=take(strength)
    inp=take(ix)
    first=take(lambda k:k)
    g=np.random.default_rng(1720000+j)
    fixed=[s(hi),[m[k][0] for k in hi],[m[k][-1] for k in hi]]
    rest=[s(lo),s(inp),s(first)]
    draws=[]
    for _ in range(1000):
        random_sign=[m[k][int(g.integers(len(m[k])))] for k in hi]
        shuffled=cycle([g.permutation(row) for row in rows])[:16]
        draws.append(fixed+[random_sign]+rest+[s(shuffled)])
    return np.array(draws,dtype=np.uint8)

def freeze():
    check(not Path('freeze.json').exists(),'already frozen')
    feat=read('features.json')['units']
    prior=read(E/'freeze.json')
    check(sha(E/'ids.npy.gz')==prior['hashes']['ids.npy.gz'],'E171 draws')
    old=np.load(io.BytesIO(gzip.decompress((E/'ids.npy.gz').read_bytes())),allow_pickle=False)
    inputs=source()
    ids=[]
    cov={}
    for j,u in enumerate(UNITS):
        p=ROOT/u/'frozen.json'
        check(sha(p)==inputs[u]['frozen.json'],u)
        f=read(p)
        check(f['parent']==feat[u]['parent'],'parent')
        a=choose(f,feat[u],j)
        b=old[j][:,[prior['arms'].index(k) for k in names[8:]]]
        d=np.concatenate([a,b],axis=1)
        check(np.isin(d[:,:-1],f['subsets']['random']).all(),'scope')
        check((np.diff(np.sort(d//2,axis=-1),axis=-1)>0).all(),'duplicate')
        check((d[:,:4]//2==d[0,0]//2).all(),'sign pairing')
        ids.append(d)
        cov[u]=dict(flippable=int((d[0,1]!=d[0,2]).sum()))
        for k in [0,4,5,6,7,10]:
            ix=np.array([e[2] for e in f['edges']])[d[:,k]]
            cov[u][names[k]]=dict(strength=float(np.mean(np.asarray(feat[u]['ma'])[ix])),
                    nonzero=float(np.mean(np.asarray(feat[u]['count'])[ix])/256))
    buf=io.BytesIO()
    np.save(buf,np.stack(ids),allow_pickle=False)
    Path('ids.npy.gz').write_bytes(gzip.compress(buf.getvalue(),mtime=0))
    dump('design.json',cov)
    dump('freeze.json',dict(units=UNITS,names=names,inputs=inputs,
        hashes={p:sha(p) for p in ('cpu.py','features.py','features.json','design.json','PROTOCOL.md','ids.npy.gz')}))
    print('frozen',sha('ids.npy.gz'))

def gate(x):
    return dict(uniform=bool(x[0].sum()<x[-2].sum()),
                fair=bool(100*x[0].sum()<=85*x[-1].sum()),
                later=bool(x[0,3:].sum()<=x[-2,3:].sum()),
                benchmark=bool(x[0].sum()<=x[9].sum()))

def evaluate():
    book=read('freeze.json')
    check(book['inputs']==source() and book['names']==names and book['units']==UNITS,'manifest')
    for p,h in book['hashes'].items(): check(sha(p)==h,p)
    ids=np.load(io.BytesIO(gzip.decompress(Path('ids.npy.gz').read_bytes())),allow_pickle=False)
    losses=[]
    for j,u in enumerate(UNITS):
        for p in ('A.npy','oracle.json'):
            check(sha(ROOT/u/p)==book['inputs'][u][p],p)
        a=np.load(ROOT/u/'A.npy',allow_pickle=False)
        check(a.shape==(256,1024) and np.isin(a,[-1,0,1]).all(),'A')
        gain=a.sum(1)
        check(gain.tolist()==read(ROOT/u/'oracle.json')['A'],'oracle')
        losses.append(gain.max()-gain[ids[j]].max(-1))
    x=np.stack(losses,axis=2)
    check((x[:,[8,9,-1]].sum(2)==[4,3,8]).all(),'controls')
    np.save('loss.npy',x,allow_pickle=False)
    rules=gate(x.sum(0))
    status='PASS' if all(rules.values()) else 'STOP'
    dump('gate.json',dict(verdict=status,rules=rules,observed=2304,missing=0))
    lines=['# E172 CPU '+status,'','A観測2304/2304、欠損0。取り逃し合計の反復平均。小さい方が良い。','',
           '|方式|初期|中期|後期|中後期|全体|層1|層7|層13|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    with open('summary.csv','w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['name',*UNITS,'initial','middle','late','later','total','layer1','layer7','layer13'])
        for k,name in enumerate(names):
            m=x[:,k].sum(0).reshape(3,3)
            r=np.array([*m.sum(1),m[1:].sum(),m.sum(),*m.sum(0)])/1000
            w.writerow([name,*(m.flatten()/1000),*r])
            lines.append('|'+name+'|'+'|'.join(f'{v:.3f}' for v in r)+'|')
    lines+=['',str(rules),'','既知seed0のみ。再抽出は独立親ではない。']
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')
    print(*lines,sep='\n')
if __name__=='__main__': {'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
