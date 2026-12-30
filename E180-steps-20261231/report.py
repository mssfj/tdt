"""Offline E180 verification and aggregation."""
import numpy as np,json,gzip,io,hashlib,csv
from pathlib import Path
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def data(f): return dict(np.load(io.BytesIO(gzip.decompress(Path(f).read_bytes()))))
def logs(j): return json.loads(gzip.decompress(Path(f'parent{j:02}.gz').read_bytes()))
names=['Same','Pool','Fixed','Cross','Uniform','FairS','UniformPool']
def verify():
    for f,d in read('freeze.json').items(): assert sha(f)==d,f
    sp=data('split.gz')
    assert len(set(sp['B'].flat)|set(sp['pool']))==50000
    n=short=accepted=0
    for j in range(12):
        runs=logs(j)
        order=np.random.default_rng(1809999).permutation(7).tolist()
        assert list(runs)==[names[i] for i in order[j%7:]+order[:j%7]]
        for k,name in enumerate(names):
            hist=runs[name]['steps']
            assert len(hist)>=(12 if k in [0,4] else 6) and hist[-1]['time']>=4
            digest=read('history.json')['digests'][j]
            state=hashlib.sha256().hexdigest()
            done=set()
            for i,r in enumerate(hist):
                n+=1
                assert r['before']==digest and r['prior']==state
                assert r['within']==(r['time']<=4)
                assert r['layer']==[1,7,13][i%3] and r['seed']==18000000+10000*j+i
                assert r['width']==(256 if k in (0,4,5) else 512)
                assert r['offset']==(0 if k==2 else i*r['width'])
                assert not i or hist[i-1]['time']<r['time']
                digest=r['after']; state=r['state']
                assert (r['prior']!=state)==(k==5)
                edges=r['edges']
                assert all(tuple(a[:3]) not in done for a in edges[::2])
                assert all(a[:3]==b[:3] and a[3]==-1 and b[3]==1 for a,b in zip(edges[::2],edges[1::2]))
                if len(edges)<256:
                    short+=1
                    assert r['reason']=='short' and digest==r['before']
                    continue
                assert len(edges)==256 and len(set(tuple(a[:3]) for a in edges))==128
                ids=r['pick']
                assert len(set(a//2 for a in ids))==16
                c,g=r['counts'],r['gain']
                a=max(range(16),key=lambda h:(c[h],g[h],-ids[h]))
                win=ids[a] if (c[a],g[a])>(0,0) else 256
                assert r['win']==win
                if win==256: assert r['reason']=='reject' and digest==r['before']
                else:
                    assert r['change']==edges[win] and digest!=r['before']
                    done.add(tuple(r['change'][:3]))
                    accepted+=1
    print('Verified 84 chains, attempts, commits (including overtime), shortages',n,accepted,short)
    return accepted

def main():
    verify()
    if not Path('b11.gz').exists(): return
    pool=data('split.gz')['pool']
    rows=[]; hashes={}; stats={}
    for j in range(12):
        f=f'b{j:02}.gz'
        hashes[f]=sha(f)
        b=data(f); y=b['y']; ar=np.arange(len(y))
        runs=logs(j)
        for k,name in enumerate(names):
            a=runs[name]['steps']; zs=b[name].astype(float)
            seq=np.concatenate([np.random.default_rng([180,j,c]).permutation(pool)
                for c in range(1+len(a)*512//len(pool))])
            assert np.array_equal(zs[0],b['Same'][0])
            hit=zs.argmax(-1)==y
            correct=zs[:,ar,y]
            ce=(np.logaddexp.reduce(zs,axis=-1)-correct).mean(1)
            zs[:,ar,y]=-np.inf
            margin=(correct-zs.max(-1)).mean(1)
            ever=np.logical_or.accumulate(hit,axis=0)&~hit[0]
            for i,value in enumerate(b[name+'_idx']):
                v=int(value)
                h=a[:v]
                obs=[seq[r['offset']:r['offset']+r['width']] for r in h]
                ids=np.concatenate(obs) if obs else []
                rescue=int((hit[i]&~hit[0]).sum()); harm=int((hit[0]&~hit[i]).sum())
                info=dict(n=v,time=h[-1]['time'] if h else 0.,seen=len(ids),unique=len(set(ids)),
                    committed=sum(r['win']<256 for r in h),short=sum(r['reason']=='short' for r in h),
                    rejected=sum(r['reason']=='reject' for r in h),net=rescue-harm,
                    correct=int(hit[i].sum()),rescue=rescue,harm=harm,relapse=int((ever[i]&~hit[i]).sum()),
                    ce=ce[i],margin=margin[i],ce_gain=ce[0]-ce[i],margin_gain=margin[i]-margin[0])
                labels=[f's{v}']+[f't{t}' for t in (0,2,4) if sum(r['time']<=t for r in a)==v]
                for label in labels:
                    rows.append(dict(seed=180005+j,name=name,cut=label,**info))
                    stats.setdefault((name,label),[]).append(info)
    with open('units.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader(); w.writerows(rows)
    groups={}
    for (name,label),vs in stats.items():
        if len(vs)!=12: continue
        totals={k:sum(d[k] for d in vs) for k in vs[0]}
        for key in ['time','ce','margin','ce_gain','margin_gain']: totals[key]/=12
        totals['no_update']=1-totals['committed']/totals['n'] if totals['n'] else None
        totals['parent_net']=[v['net'] for v in vs]
        groups.setdefault(label,{})[name]=totals
    def diff(a,b,x='t4',y='t4'):
        u=groups[x][a]; v=groups[y][b]
        ds=np.subtract(u['parent_net'],v['parent_net'])
        return dict(delta=u['net']-v['net'],diff=ds.tolist(),wtl=[int(sum(op)) for op in [ds>0,ds==0,ds<0]],noninferior=int(sum(ds>=0)))
    contrasts=dict(uniform=diff('Same','Uniform'),fair=diff('Same','FairS'),pool=diff('Same','Pool'),
        late=diff('Same','Same','t4','t2'),equal_data=diff('Same','Pool','s12','s6'),
        equal_steps=diff('Same','Pool','s6','s6'),pool_control=diff('Pool','UniformPool','s6','s6'),
        fixed=diff('Pool','Fixed','s6','s6'))
    g=contrasts
    def state(x): return 'PASS' if x else 'STOP'
    summary=groups['t4']
    gates=dict(G1=state(summary['Same']['net']>0 and g['uniform']['delta']>0 and g['fair']['delta']>0
        and g['uniform']['noninferior']>=8 and g['late']['delta']>0),
        tradeoff=state(g['pool']['delta']>=0),G2='Same' if g['equal_data']['delta']>0 else 'Pool' if g['equal_data']['delta']<0 else 'tie',
        pool_control=state(g['pool_control']['delta']>0),
        G3=state(g['fixed']['delta']>0 and g['fixed']['noninferior']>=8))
    if not sum(d['committed'] for d in summary.values()): gates={k:'HOLD' for k in gates}
    result=dict(gates=gates,contrasts=g,groups=groups,hashes=hashes,budget=read('budget.json'))
    assert sum(result['budget'].values())<=600
    Path('results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(gates,g)
    for name in names:
        print(name,[groups[l][name]['net'] for l in ['t2','t4','s6']],summary[name])
    print(result['budget'])
if __name__=='__main__': main()
