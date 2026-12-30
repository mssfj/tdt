"""Offline E178 replay and aggregation. No model execution."""
import numpy as np, csv, json, hashlib, gzip, io, zipfile
from pathlib import Path
def sha(b): return hashlib.sha256(b).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def unpack(b): return dict(np.load(io.BytesIO(gzip.decompress(b))))
def data(f): return unpack(Path(f).read_bytes())
def dump(f,obj): Path(f).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def gate(loss,net,t,reject):
    b,raw,r,c,f,u=loss.sum(0)
    n=int((loss[:,0]<=loss[:,-1]).sum())
    conditions=dict(uniform=100*b<=85*u,fair=b<=f,cross=b<=c,parents=n>=11,
            tenfold=10*t[0,0]<=t[1,0],direct=t[0,0]<t[2,0])
    g1='HOLD' if len(loss)!=16 or u==0 else 'PASS' if all(conditions.values()) else 'STOP'
    result=dict(G1=g1,checks={k:bool(v) for k,v in conditions.items()},noninferior=n,
        old_fair15=bool(100*b<=85*f) if f else None,old_all=n==16)
    for i,q in enumerate('PC'):
        m,_,_,_,ff,uu=net[i].sum(0)
        checks=dict(positive=m>0,uniform=m>uu,fair=m>=ff,faster=t[0,i+1]<t[1,i+1])
        result[q]=dict(state='HOLD' if reject[i] or len(loss)!=16 else 'PASS' if all(checks.values()) else 'STOP',
            checks={k:bool(v) for k,v in checks.items()})
    both=[g1,result['P']['state']]
    result['decision']='HOLD' if 'HOLD' in both else 'GO' if both==['PASS','PASS'] else 'STOP'
    return result

def main():
    for f in ['freeze.json','lock.json']:
        for k,v in read(f)['hashes'].items(): assert sha(Path(k).read_bytes())==v,k
    names=read('freeze.json')['names']
    src=read('rows.json')
    assert len(src)==48
    ids=np.concatenate([data(f'ids{i}.gz')['ids'] for i in range(3)]).astype(int)
    assert ids.shape==(48,1005,16) and np.all(np.diff(np.sort(ids//2,axis=-1),axis=-1)>0)
    dec=data('decisions.gz')
    picks=dec['chosen']
    assert picks.shape==(48,2,1005)
    assert np.all((picks==256)|np.any(ids[:,None,:,:]==picks[:,:,:,None],axis=-1))
    clocks=np.median(dec['times'],axis=1)*1000
    archive=Path('audit.zip')
    if not archive.exists():
        with zipfile.ZipFile(archive,'x') as z:
            for i in range(48): z.write(f'a{i:02}.gz')
    hashes={}; records=[]; audits=[]; metrics=[]
    with zipfile.ZipFile(archive) as z:
        for i,meta in enumerate(src):
            raw=z.read(f'a{i:02}.gz')
            hashes[i]=sha(raw)
            obs=unpack(raw)
            d=obs['d']
            assert d.shape==(256,1024) and np.isin(d,[-1,0,1]).all() and np.isfinite(obs['ce']).all()
            audits.append(float(obs['sec']))
            b=np.append(d.sum(1),0)
            best=b[ids[i]].max(1)
            m={'loss':b[:256].max()-best,'best':best,'agree':picks[i,0]==picks[i,1]}
            for j,q in enumerate('PC'):
                chosen=picks[i,j]
                a=b[chosen]
                sets=dict(net=a,gap=best-a,reject=chosen==256,positive=a>0,negative=a<0,
                    rescue=np.append((d>0).sum(1),0)[chosen],harm=np.append((d<0).sum(1),0)[chosen],
                    ce=np.append(obs['ce'],0)[chosen],
                    in_sample=np.append(dec['d'][i,j].sum(1),0)[chosen])
                assert np.all(sets['in_sample']>=0) and np.array_equal(sets['rescue']-sets['harm'],a)
                m.update({q+'_'+k:v for k,v in sets.items()})
            metrics.append(m)
            for k,name in enumerate(names):
                row=dict(unit=i,seed=meta['seed'],layer=meta['layer'],name=name,oracle=b[:256].max(),
                    selection_ms=clocks[i,0,0] if k==0 else clocks[i,1,0] if k==4 else '')
                for key,v in m.items(): row[key]=float(v[k]) if k<5 else v[5:].mean()
                records.append(row)
    with open('units.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader(); w.writerows(records)
    raw={k:np.stack([m[k] for m in metrics]) for k in metrics[0]}
    np.savez_compressed('metrics.npz',**raw)
    # Keep counts scaled by 1000 until all gate comparisons have finished.
    v={k:np.column_stack([a[:,:5].astype(float)*1000,a[:,5:].sum(1)]) for k,a in raw.items()}
    def group(ix):
        return {k:(a[ix].sum(0)/1000).tolist() for k,a in v.items()}
    def parent(k): return v[k].reshape(16,3,6).sum(1)
    t=clocks.mean(0)
    g=gate(parent('loss'),[parent(q+'_net') for q in 'PC'],t,[(picks[:,j]==256).all() for j in range(2)])
    np.save('clocks.npy',clocks)
    mc={}
    for k in ['loss','P_net','C_net','agree']:
        totals=raw[k][:,5:].sum(0)
        mc[k]=dict(mean=float(totals.mean()),sd=float(totals.std(ddof=1)),mcse=float(totals.std(ddof=1)/np.sqrt(1000)))
    result=dict(names=names,gate=g,total=group(slice(None)),parents={str(178005+i):group(slice(i*3,i*3+3)) for i in range(16)},
        layers={l:group(slice(i,48,3)) for i,l in enumerate([1,7,13])},ms=t.tolist(),uniform=mc,
        diagnostics=[*dec['seconds'].sum(0),sum(audits)],budget=read('budget.json'),sha=hashes)
    assert sum(result['budget'].values())<=600
    dump('results.json',result)
    for k in ['names','gate','total','ms','uniform','diagnostics','budget']: print(k,result[k])
if __name__=='__main__': main()
