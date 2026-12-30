import numpy as np,json,gzip,io,hashlib,csv
from pathlib import Path
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def data(f): return dict(np.load(io.BytesIO(gzip.decompress(Path(f).read_bytes()))))
def logs(j): return json.loads(gzip.decompress(Path(f'run{j:02}.gz').read_bytes()))
names=['Same','Cross','Swap']
dirs=['XX','XY','YX','YY']
def write(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def validate(r,i,seed):
    assert r['layer']==[1,7,13][i%3] and r['seed']==seed
    edges=r['edges']
    if len(edges)<256:
        assert r['reason']=='short' and r['win']==256 and r['before']==r['after']
        return 0,0
    assert len(set(tuple(a[:3]) for a in edges))==128 and len(edges)==256
    assert all(a[:3]==b[:3] and a[-1]==-1 and b[-1]==1 for a,b in zip(edges[::2],edges[1::2]))
    ids=r['pick']
    assert len(set(a//2 for a in ids))==16
    c,g=r['counts'],r['gain']
    a=max(range(16),key=lambda h:(c[h],g[h],-ids[h]))
    win=ids[a] if (c[a],g[a])>(0,0) else 256
    assert r['win']==win
    if win==256:
        assert r['reason']=='reject' and r['after']==r['before']
        return 0,0
    assert edges[win]==r['change'] and r['after']!=r['before']
    return c[a],g[a]
def verify():
    for f,d in read('freeze.json').items(): assert sha(f)==d,f
    sp=data('split.gz')
    assert len(set(sp['B'].flat)|set(sp['D'].flat)|set(sp['pool']))==50000
    parity=[]; count=0
    for j in range(12):
        doc=logs(j)
        for k,name in enumerate(names):
            hist=doc['runs'][name]['steps']
            assert len(hist)>=(48 if k==1 else 96) and hist[-1]['time']>=10
            digest=read('history.json')['digests'][j]; done=set()
            for i,r in enumerate(hist):
                assert r['before']==digest and r['within']==(r['time']<=10)
                assert not i or hist[i-1]['time']<r['time']
                digest=r['after']
                a=2*i if k==1 else i
                assert r['offsets']==[256*a,256*[a,a+1,a^1][k]]
                assert all(tuple(e[:3]) not in done for e in r['edges'][::2])
                c,g=validate(r,i,18100000+10000*j+i)
                if r['win']<256: done.add(tuple(r['change'][:3]))
                parity.append(dict(seed=j+181005,method=name,attempt=i+1,role='first' if i%2==0 else 'second',
                  within=r['within'],time=r['time'],reason=r['reason'],count=c,margin=g,density=1-r['zeros']/r['size'],
                  available=r['available'],prep=r['seconds'][0],select=r['seconds'][1],accept=r['seconds'][2]))
                count+=1
        for i in [0,24,48]:
            base=doc['runs']['Same']['steps'][i]['before']
            a=doc['fork'][str(i)]
            for dr in dirs:
                r=a[dr]
                assert r['before']==base and len(r['edges'])==256 and r['edges']==a['XX']['edges']
                assert r['pick']==a[dr[0]+'X']['pick']
                validate(r,i,19100000+10000*j+i)
    write('attempts.csv',parity)
    print('Verified 36 trajectories,',count,'attempts and 144 fork decisions')
def diff(v):
    v=np.asarray(v)
    return dict(total=float(v.sum()),parents=v.tolist(),wtl=[int(sum(q)) for q in (v>0,v==0,v<0)],
        noninferior=int(sum(v>=0)),without_max=float(v.sum()-max(0,v.max())))
def evaluate(z,y):
    z=z.astype(float)
    truth=z[np.arange(len(y)),y]
    ce=(np.logaddexp.reduce(z,axis=1)-truth).mean()
    hit=z.argmax(1)==y
    z[np.arange(len(y)),y]=-np.inf
    return hit,ce,(truth-z.max(1)).mean()
def delta(a,b):
    hit,ce,m=a
    new,c,n=b
    return dict(net=int(new.sum())-int(hit.sum()),rescue=int((new&~hit).sum()),harm=int((hit&~new).sum()),
        correct=int(new.sum()),ce=c,margin=n,ce_gain=ce-c,margin_gain=n-m)
def main():
    verify()
    if not Path('logits11.gz').exists(): return
    pool=data('split.gz')['pool']
    rows=[]; branches=[]; hashes={}; stats={}
    for j in range(12):
        f=f'logits{j:02}.gz'
        hashes[f]=sha(f)
        b=data(f); y=b['y']; doc=logs(j)
        for k,name in enumerate(names):
            a=doc['runs'][name]['steps']
            seq=np.concatenate([np.random.default_rng([181,j,c]).permutation(pool)
                for c in range(1+len(a)*512//len(pool))])
            assert np.array_equal(b[name][0],b['Same'][0])
            zs={int(i):evaluate(z,y) for i,z in zip(b[name+'_idx'],b[name])}
            cuts={f't{t}':sum(r['time']<=t for r in a) for t in (0,4,10)}
            cuts.update({f's{v}':v for v in ([24,48] if k==1 else [24,48,96])})
            for label,v in cuts.items():
                h=a[:v]
                ids=[seq[o:o+256] for r in h for o in r['offsets']]
                info=dict(n=v,time=h[-1]['time'] if h else 0.,assigned=256*(v if k==0 else 2*v if k==1 else v+v%2),
                    select_seen=256*v,accept_seen=256*v,unique=len(set(np.concatenate(ids))) if ids else 0,
                    positive=sum(r['reason']=='positive' for r in h),margin_only=sum(r['reason']=='margin' for r in h),
                    short=sum(r['reason']=='short' for r in h),reject=sum(r['reason']=='reject' for r in h),
                    **delta(zs[0],zs[v]))
                rows.append(dict(seed=181005+j,method=name,cut=label,**info))
                stats.setdefault((name,label),[]).append(info)
            if name=='Same':
                for i in [0,24,48]:
                    for dr in dirs:
                        branches.append(dict(seed=j+181005,step=i,direction=dr,**delta(zs[i],evaluate(b[dr+str(i)],y))))
    write('snapshots.csv',rows);write('forks.csv',branches)
    groups={}
    for (name,label),vs in stats.items():
        assert len(vs)==12
        totals={k:sum(d[k] for d in vs) for k in vs[0]}
        for key in ['time','ce','margin','ce_gain','margin_gain']: totals[key]/=12
        totals['parent_net']=[v['net'] for v in vs]
        groups.setdefault(label,{})[name]=totals
    def n(k,t): return np.array(groups[t][k]['parent_net'])
    g1=diff(n('Cross','t10')-n('Same','t10'))
    checks=dict(positive=bool(n('Cross','t10').sum()>0),better=g1['total']>0,parents=g1['noninferior']>=8,robust=g1['without_max']>0)
    g2={k:diff(n(k,'t10')-n(k,'t4')) for k in names[:2]}
    g3={}
    for k,t,r,u in [('Cross','s48','Same','s48'),('Same','s96','Cross','s48'),('Swap','s96','Cross','s48'),
                     ('Swap','s48','Same','s48'),('Swap','s96','Same','s96')]:
        g3[k+t+'-'+r+u]=diff(n(k,t)-n(r,u))
    f=np.array([v['net'] for v in branches]).reshape(12,3,4)
    effects=(f[:,:,1]+f[:,:,2]-f[:,:,0]-f[:,:,3])/2
    fork={i:diff(a) for i,a in zip(['0','24','48','total'],[*effects.T,effects.sum(1)])}
    gates={'G1':'PASS' if all(checks.values()) else 'STOP',**{'G2_'+k:'PASS' if d['total']>0 and d['noninferior']>=8 else 'STOP' for k,d in g2.items()}}
    result=dict(gates=gates,checks=checks,G1=g1,G2=g2,G3=g3,fork=fork,directions=f.sum(0).tolist(),groups=groups,hashes=hashes,budget=read('budget.json'))
    assert sum(result['budget'].values())<=600
    Path('results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for k in ['gates','checks','G1','G2','G3','fork','directions','budget']:print(k,result[k])
    for label,v in groups.items(): print(label,[(k,t['net'],t['n'],round(t['time'],3)) for k,t in v.items()])
if __name__=='__main__': main()
