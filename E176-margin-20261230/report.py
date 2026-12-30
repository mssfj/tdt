"""Standalone NumPy replay, from audit.zip or per-unit files."""
import json,hashlib,io,gzip,zipfile,csv
from pathlib import Path
import numpy as np

def read(f): return json.loads(Path(f).read_bytes())
def sha(b): return hashlib.sha256(b).hexdigest()
def unpack(b): return np.load(io.BytesIO(gzip.decompress(b)),allow_pickle=False)
def gate(a):
    m,c,f,h,u=a.sum(0)
    checks=dict(uniform=m<u,shuffle=m<h,fair=100*m<=85*f,
                parents=all(r[0]<=r[4] for r in a))
    state='HOLD' if len(a)!=12 or f==0 else 'PASS' if all(checks.values()) else 'STOP'
    return state,{k:bool(v) for k,v in checks.items()},bool(state=='PASS' and m<c)

def rank(a,b):
    order=sorted(range(256),key=lambda i:(-float(a[i]),-float(b[i]),i))
    chosen={}
    for i in order: chosen.setdefault(i//2,i)
    return list(chosen.values())[:16]

def report():
    manifest=read('freeze.json')
    for f,h in manifest['hashes'].items():
        assert sha(Path(f).read_bytes())==h,f
    arms=manifest['arms']
    sub=unpack(Path('split.gz').read_bytes())
    assert np.unique(np.concatenate([sub['P'],sub['A']],1)).size==17920
    meta=read('rows.json')
    assert len(meta)==42
    archive=Path('audit.zip')
    if not archive.exists():
        with zipfile.ZipFile(archive,'x') as z:
            for j in range(42): z.write(f'a{j:02}.gz')
    losses=[]; rows=[]; hashes={}
    with zipfile.ZipFile(archive) as z:
        for j,r in enumerate(meta):
            if j%6==0:
                s=unpack(Path(f'sub{j//6}.gz').read_bytes())
                batch={k:s[k] for k in s.files}
            ids,d,g,cost=[batch[k][j%6] for k in ['ids','d','gain','cost']]
            assert ids.shape==(2003,16) and np.all(np.diff(np.sort((ids//2).astype(int),axis=1))>0)
            zero=np.zeros(256)
            assert np.array_equal(ids[:3],[rank(zero,g),rank(d.sum(1),g),rank(zero,-cost)])
            assert np.isfinite(g).all() and r['zero']==int((d==0).sum())
            name=f'a{j:02}.gz'
            raw=z.read(name)
            hashes[name]=sha(raw)
            obs=unpack(raw)
            diff=obs['d']
            assert diff.shape==(256,1024) and np.isin(diff,[-1,0,1]).all() and np.isfinite(obs['ce']).all()
            score=diff.sum(1)
            v=score.max()-score[ids].max(1)
            losses.append(v)
            t=np.median(r['times'],axis=0)*1000
            rows.append(dict(unit=j,seed=r['seed'],stage=r['stage'],layer=r['layer'],
                oracle=int(score.max()),suffix=r['suffix'],zero=r['zero'],audit_s=float(obs['seconds']),
                margin_ms=t[0],fair_ms=t[1],direct_ms=t[2],
                shared=len(set(ids[0])&set(ids[1]))))
    v=np.stack(losses)
    a=np.column_stack([1000*v[:,:3],v[:,3:1003].sum(1),v[:,1003:].sum(1)])
    for r,l in zip(rows,a):
        r.update(zip(arms,l/1000))
        r.update({'vs_'+k:x/1000 for k,x in zip(arms[1:],l[0]-l[1:])})
    with open('units.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.save('loss.npy',v)
    def summary(ix):
        group=[rows[j] for j in ix]
        m,f,b=np.mean([[r[k] for k in ('margin_ms','fair_ms','direct_ms')] for r in group],axis=0)
        return dict(loss=dict(zip(arms,a[list(ix)].sum(0)/1000)),ms=[m,f,b],ratio=m/f,
                zero=sum(r['zero'] for r in group)/(65536*len(group)),shared=sum(r['shared'] for r in group),
                audit=sum(r['audit_s'] for r in group),suffix=sum(r['suffix'] for r in group))
    primary=summary(range(36))
    by_parent=a.reshape(14,3,5).sum(1)
    state,conditions,claim=gate(by_parent[:12])
    m,f,b=primary['ms']
    assert sum(read('budget.json').values())<=600
    result=dict(gate=state,checks=conditions,claim_over_cross=claim,
            speed='PASS' if m<=f/10 and m<b else 'STOP',initial=primary,
            layers={str(i):summary(range(k,36,3)) for k,i in enumerate([1,7,13])},
            parents={str(meta[j]['seed'])+'_'+meta[j]['stage']:summary(range(j,j+3)) for j in range(0,42,3)},
            audit_sha=hashes,budget=read('budget.json'))
    Path('gate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(state,conditions,'over Cross',claim,'speed',result['speed'])
    print(primary)
    print(arms)
    print(by_parent/1000)
    print([l['loss'] for l in result['layers'].values()])
    print(result['budget'])
if __name__=='__main__': report()
