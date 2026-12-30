"""Offline gates. All methods ordered as in freeze.json."""
import numpy as np, csv, json, hashlib, gzip, io, zipfile
from pathlib import Path
def sha(b): return hashlib.sha256(b).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def unpack(b): return dict(np.load(io.BytesIO(gzip.decompress(b))))
def data(f): return unpack(Path(f).read_bytes())
def dump(f,obj): Path(f).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def reduce_draws(a):
    return np.concatenate([a[...,:4],a[...,4:].mean(axis=-1,keepdims=True)],axis=-1)
def gates(loss,net,matched,pool,t,informative=True):
    b,r,c,f,u=loss.sum(0)
    n=int((loss[:,0]<=loss[:,-1]).sum())
    first=dict(uniform=b<=.85*u,fair=b<=f,cross=b<=c,parents=n>=11,
        tenfold=10*t[0,0]<=t[1,0],direct=t[0,0]<t[2,0])
    m,_,_,ff,uu=net.sum(0)
    diff=net[:,0]-matched[:,0]
    second=dict(positive=m>0,same=m>matched[:,0].sum(),uniform=m>uu,fair=m>=ff,
        parents=sum(diff>=0)>=11,speed=t[0,2]<t[1,2])
    hold=len(loss)!=16 or not u or not informative
    def state(ok): return 'HOLD' if hold else 'PASS' if ok else 'STOP'
    return dict(G1=state(all(first.values())),G2=state(all(second.values())),G3=state(m>pool),
        checks1={k:bool(v) for k,v in first.items()},checks2={k:bool(v) for k,v in second.items()},
        legacy_fair15=bool(b<=.85*f) if f else None,legacy_all=n==16,noninferior=n,
        win_tie_loss=[int(sum(a)) for a in (diff>0,diff==0,diff<0)],parent_diff=diff.tolist())

def main():
    for f in ['freeze.json','lock.json']:
        for k,v in read(f)['hashes'].items(): assert sha(Path(k).read_bytes())==v,k
    names=read('freeze.json')['names']
    rows=read('rows.json')
    ids=np.concatenate([data(f'ids{i}.gz')['ids'] for i in range(3)]).astype(int)
    pools=data('scores.gz')['pool']
    de=data('decisions.gz')
    win=de['chosen']
    assert ids.shape==(48,2,1004,16) and np.array_equal(ids[:,0,4:],ids[:,1,4:])
    assert all(np.all(np.diff(np.sort(a//2,axis=-1))>0) for a in (ids,pools))
    assert np.array_equal(win[:,0,:,4:],win[:,1,:,4:])
    zpath=Path('audit.zip')
    if not zpath.exists():
        with zipfile.ZipFile(zpath,'x') as z:
            for j in range(48): z.write(f'a{j:02}.gz')
    hashes=[]; seconds=[]; unitrows=[]; raw=[]
    with zipfile.ZipFile(zpath) as z:
        for j,row in enumerate(rows):
            buf=z.read(f'a{j:02}.gz')
            hashes.append(sha(buf)); obs=unpack(buf)
            seconds.append(float(obs['sec']))
            d=obs['d']
            assert d.shape==(256,1024) and np.isin(d,[-1,0,1]).all() and np.isfinite(obs['ce']).all()
            score=np.append(d.sum(1),0)
            peak=score[:256].max()
            def audit(groups,w):
                assert np.all((w==256)|np.any(groups==w[...,None],axis=-1))
                best=score[groups].max(-1)
                net=score[w]
                return dict(loss=peak-best,net=net,gap=best-net,reject=w==256,
                    rescue=np.append((d>0).sum(1),0)[w],harm=np.append((d<0).sum(1),0)[w],
                    ce=np.append(obs['ce'],0)[w],positive=net>0,negative=net<0)
            a=audit(np.broadcast_to(ids[j,:,None],(2,2,1004,16)),win[j])
            q=audit(pools[j],de['pool'][j])
            raw.append({**a,**{'pool_'+k:v for k,v in q.items()}})
    raw={k:np.stack([r[k] for r in raw]).astype(float) for k in raw[0]}
    np.savez_compressed('metrics.npz',**raw)
    stats={}; mc={}
    for key,v in raw.items():
        if key.startswith('pool_'): continue
        vec=dict(XX=v[:,0,0],XY=v[:,0,1],YX=v[:,1,0],YY=v[:,1,1])
        vec.update(cross=(vec['XY']+vec['YX'])/2,same=(vec['XX']+vec['YY'])/2)
        assert np.array_equal(vec['cross'][:,4:],vec['same'][:,4:])
        for dr,vals in vec.items():
            stats.setdefault(dr,{})[key]=reduce_draws(vals)
            sums=vals[:,4:].sum(0)
            mc.setdefault(dr,{})[key]=[float(sums.mean()),float(sums.std(ddof=1)/np.sqrt(1000))]
        stats.setdefault('pool',{})[key]=raw['pool_'+key]
    def group(ix):
        return {dr:{k:a[ix].sum(0).tolist() for k,a in vals.items()} for dr,vals in stats.items()}
    for j,row in enumerate(rows):
        for dr,vals in stats.items():
            for i,name in enumerate(names if dr!='pool' else ['Pool64','Pool128']):
                unitrows.append(dict(unit=j,seed=row['seed'],layer=row['layer'],direction=dr,method=name,
                    **{k:a[j,i] for k,a in vals.items()}))
    with open('units.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=unitrows[0])
        w.writeheader();w.writerows(unitrows)
    t=np.median(de['times'],axis=2)*1000
    pt=np.median(de['pooltimes'],axis=2)*1000
    tm=t.mean((0,1))
    def parents(dr,k): return stats[dr][k].reshape(16,3,5).sum(1)
    result=dict(names=names,gate=gates(parents('cross','loss'),parents('cross','net'),parents('same','net'),
        stats['pool']['net'][:,0].sum(),tm,np.any(win!=256)),total=group(slice(None)),
        parents={str(179005+i):group(slice(i*3,i*3+3)) for i in range(16)},
        layers={l:group(slice(i,48,3)) for i,l in enumerate([1,7,13])},ms=tm.tolist(),by_direction=t.mean(0).tolist(),
        pool_ms=pt.mean(0).tolist(),uniform=mc,diagnostics=[*de['seconds'].sum(0),sum(seconds)],budget=read('budget.json'),sha=hashes)
    assert sum(result['budget'].values())<=600
    dump('results.json',result)
    for k in ['names','gate','ms','pool_ms','diagnostics','budget']: print(k,result[k])
    for dr,a in result['total'].items(): print(dr,'net',a['net'],'loss',a['loss'])
if __name__=='__main__': main()
