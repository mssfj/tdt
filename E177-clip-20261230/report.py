"""Recompute all gates, pairing and continuous diagnostics from the frozen files."""
import numpy as np
import hashlib,json,zipfile,gzip,io,csv
from pathlib import Path
def h(b): return hashlib.sha256(b).hexdigest()
def load(b): return dict(np.load(io.BytesIO(gzip.decompress(b))))
def read(f): return json.loads(Path(f).read_bytes())
def csvout(f,rows):
    with open(f,'w') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def ranks(x):
    _,idx,n=np.unique(x,return_inverse=True,return_counts=True)
    return (n.cumsum()-(n+1)/2)[idx]
def rho(a,b):
    x,y=ranks(a),ranks(b)
    return float(np.corrcoef(x,y)[0,1]) if x.std()*y.std() else None

def rank(a,c):
    order=sorted(range(len(a)),key=lambda i:(-float(c[i]),-float(a[i]),i))
    picked={}
    for i in order: picked.setdefault(i//2,i)
    return list(picked.values())[:16],np.argsort(order)
def gain(m,dm,t):
    return (np.clip(m+dm,-t,t)-m).sum(1) if t else np.zeros(len(dm))
def gate(a,t):
    m,c,f,u=a.sum(0)[[0,6,14,15]]
    n=int(sum(p[0]<=p[-1] for p in a))
    acc=dict(uniform=100*m<=85*u,fair=m<=f,cross=m<=c,parents=n>=8)
    speed=dict(fair=10*t[0]<=t[1],direct=t[0]<t[2])
    return dict(state='HOLD' if len(a)!=12 or u==0 else 'GO' if all(acc.values()) and all(speed.values()) else 'STOP',
        accuracy={k:bool(v) for k,v in acc.items()},speed={k:bool(v) for k,v in speed.items()},
        parent_count=n,legacy_fair15=bool(100*m<=85*f) if f else None,legacy_all=n==12)

def main():
    manifest=read('freeze.json')
    for f,digest in manifest['hashes'].items(): assert h(Path(f).read_bytes())==digest,f
    names=manifest['names']
    roots=read('../E176-margin-20261230/rows.json')
    assert len(roots)==42
    if not Path('audit.zip').exists():
        with zipfile.ZipFile('audit.zip','x') as z:
            for i in range(42): z.write(f'a{i:02}.gz')
    rows=[]; pairs=[]; probes=[]; hashes={}; times=[]; costs=[]; pl=[]; bl=[]
    with zipfile.ZipFile('audit.zip') as z:
        for j,root in enumerate(roots):
            raw=z.read(f'a{j:02}.gz')
            hashes[j]=h(raw)
            obs=load(raw)
            s=load(Path(f'u{j:02}.gz').read_bytes())
            ids=s['ids']
            assert ids.shape==(1015,16) and np.all(np.diff(np.sort(ids.astype(int)//2,axis=1))>0)
            assert obs['d'].shape==(256,1024) and np.isin(obs['d'],[-1,0,1]).all()
            tm=np.median(s['times'],axis=0)*1000
            times.append(tm)
            costs.append([float(s['ptime']),float(obs['sec'])])
            unit=dict(j=j,seed=root['seed'],layer=root['layer'],stage=root['stage'])
            row=dict(**unit,tau=float(s['t']),clip_ms=tm[0],fair_ms=tm[1],direct_ms=tm[2],
                p_sec=costs[-1][0],b_sec=costs[-1][1])
            for prefix,d,out in [('P',s['d'],pl),('B',obs['d'],bl)]:
                g=d.sum(1)
                v=g.max()-g[ids].max(1)
                row[prefix+'_max']=g.max()
                out.append(v)
                row.update(zip([prefix+'_'+k for k in names],list(v[:15])+[v[15:].mean()]))
            rows.append(row)
            b,r,m,t=s['b'],s['r'],s['m'],s['t']
            assert np.array_equal(ids[14],rank(-s['cost'],np.zeros(256))[0])
            for k,name in enumerate(names[:7]):
                ix=b if k<2 else r if k<5 else np.arange(256)
                scores=[]
                for offset,sg,ct in [(0,'G','C'),(7,'ga','ca')]:
                    a=s[sg][k]
                    c=s[ct] if k==6 else np.zeros(256)
                    top,rk=rank(a,c)
                    assert np.array_equal(top,ids[k+offset])
                    scores.append(rk if k==6 else a)
                if k<5:
                    new=m[ix]+(s['db'] if k<2 else s['dr'])
                    pred=((new>0)|((new==0)&s['tie'][ix])).astype(int)-s['corr'][ix]
                else: pred=s['dp']
                ref=s['d'][:,ix]
                pairs.append(dict(**unit,rule=name,rho=rho(*scores),shared=len(set(ids[k])&set(ids[k+7])),
                    B_proxy_minus_actual=bl[-1][k]-bl[-1][k+7],P_proxy_minus_actual=pl[-1][k]-pl[-1][k+7],
                    equal=int((pred==ref).sum()),total=ref.size,events=int((ref!=0).sum()),
                    rescue=int((ref>0).sum()),harm=int((ref<0).sum()),
                    matched_rescue=int(((ref>0)&(pred>0)).sum()),matched_harm=int(((ref<0)&(pred<0)).sum())))
            q=np.arange(0,64,2)
            changes=[s['db'][q],s['inj'],s['normal64'],s['actual'][q][:,b]]
            for title,i,k in [('proxy_inject',0,1),('inject_normal64',1,2),('normal64_full',2,3),('proxy_full',0,3)]:
                a,d=changes[i],changes[k]
                error=a-d
                for method in ['raw','clip']:
                    ga,gd=[gain(m[b],v,t) if method=='clip' else v.sum(1) for v in (a,d)]
                    ra,rd=[rank(v,np.zeros(32))[1] for v in (ga,gd)]
                    probes.append(dict(**unit,pair=title,method=method,mae=abs(error).mean(),
                        bias=error.mean(),maximum=abs(error).max(),different=np.count_nonzero(error),
                        rho=rho(ga,gd),shift=np.sum(ra!=rd),changed_top=16-len(set(np.argsort(ra)[:16])&set(np.argsort(rd)[:16])),
                        tie_flips=int(np.triu((ga[:,None]==ga)!=(gd[:,None]==gd),1).sum())))
    csvout('units.csv',rows)
    csvout('pairs.csv',pairs)
    csvout('probes.csv',probes)
    def agg(v):
        x=np.stack(v)
        return np.column_stack([1000*x[:,:15],x[:,15:].sum(1)])
    A=agg(bl); P=agg(pl)
    np.savez_compressed('loss.npz',P=pl,B=bl)
    def summary(ix):
        return dict(B=dict(zip(names,A[ix].sum(0)/1000)),P=dict(zip(names,P[ix].sum(0)/1000)),
            ms=np.mean(np.array(times)[ix],axis=0).tolist())
    first=summary(slice(36))
    byparent=A[:36].reshape(12,3,16).sum(1)
    decision=gate(byparent,first['ms'])
    result=dict(gate=decision,initial=first,parents=[summary(slice(i,i+3)) for i in range(0,42,3)],
        layers={k:summary(slice(i,36,3)) for i,k in enumerate([1,7,13])},
        costs=np.sum(costs,axis=0).tolist(),budget=read('budget.json'),hashes=hashes)
    assert sum(result['budget'].values())<=600
    Path('gate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(decision,first)
    print('parent totals BClip, Uniform',byparent[:,[0,15]]/1000)
    print('P, B times',result['costs'],result['budget'])
if __name__=='__main__': main()
