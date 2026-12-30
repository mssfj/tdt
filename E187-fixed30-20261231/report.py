import numpy as np,json,gzip,io,hashlib,csv
from pathlib import Path
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def data(f): return dict(np.load(io.BytesIO(gzip.decompress(Path(f).read_bytes()))))
def logs(j): return json.loads(gzip.decompress(Path(f'run{j:02}.gz').read_bytes()))
names=['T8','T4']
groups=[['t0','t8','t16','t22','t30'],['t0','s144','s288','s432'],['t0','a128','a256','a384']]
labels=list(dict.fromkeys(sum(groups,[])))

def write(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def historical_selection(sp):
    from steps import H,E,V,W,U,Z,images
    ids=set()
    for f in read(H/'history.json')['prior']:
        ids.update(read(f).get('P',[]))
    for f in [E/'submitted.gz',H/'choices.gz',V/'split.gz',W/'split.gz',U/'split.gz',Z/'split.gz']:
        a=data(f)
        for key in ('P','X','Y'):
            if key in a: ids.update(a[key].flat)
    for n,folder in enumerate(['E180-steps','E181-swap','E182-edit','E183-accept','E184-top8','E185-carbon-r','E186-rank-width'],180):
        root=Path('../'+folder+'-20261231')
        pool=data(root/'split.gz')['pool']
        for j in range(12 if n<=183 else 8):
            name=('parent' if n==180 else 'run')+f'{j:02}.gz'
            obj=json.loads(gzip.decompress((root/name).read_bytes()))
            histories=obj if n==180 else obj['runs']
            for run in histories.values():
                seq=np.empty(0)
                for r in run['steps']:
                    if r.get('reason')=='short': continue
                    start=r['offsets'][0] if n==181 else r['offset']
                    width=r['width'] if n==180 and run is not histories['Cross'] else 256
                    if start==0 or start+width>len(seq):
                        seq=np.concatenate([np.random.default_rng([n,j,c]).permutation(pool) for c in range(1+(start+width)//len(pool))])
                    ids.update(seq[start:start+width])
    known={images[i].tobytes() for i in ids}
    overlap={label:dict(id=len(set(arr.flat)&ids),raw=len({images[i].tobytes() for i in arr.flat}&known),total=arr.size)
             for label,arr in sp.items()}
    Path('selection-history.json').write_text(json.dumps(overlap))
    print('Recorded selection overlap',overlap)

def verify():
    from steps import draw,p,diagnostic,advance,stream,images,step,prepare
    for f,d in read('freeze.json').items(): assert sha(f)==d,f
    sp=data('split.gz')
    allids=set(sp['B'].flat)|set(sp['pool'])
    assert sp['B'].shape==(8,1024) and len(allids)==len({images[i].tobytes() for i in allids})==50000
    assert sha('split.gz')==read('B.json')['ids']
    assert hashlib.sha256(sp['B'].tobytes()).hexdigest()==read('B.json')['B']
    historical_selection(sp)
    details=[];missing=[];short=0
    for j in range(8):
        doc=logs(j)
        assert diagnostic(doc['runs'])==doc['diag']
        histories=[doc['runs'][n]['steps'] for n in names]
        for i,rr in enumerate(zip(*histories)):
            assert len({r['batch'] for r in rr})==len({tuple(r['vs']) for r in rr})==1
            if not i:
                for field in ('edges','rank','delta','boundary','before'):
                    assert rr[0][field]==rr[1][field]
                assert rr[0]['pick'][:4]==rr[1]['pick']
        for k,name in enumerate(names):
            missing.extend([[187005+j,name,c] for c,v in doc['diag'][k].items() if v is None])
            net=p.parent(187005+j,'initial',1)[0]
            hist=doc['runs'][name]['steps']
            assert hist[-1]['time']>=30 and hist[-2]['time']<30
            seq=stream(sp['pool'],j,len(hist)*256)
            replay=p.parent(187005+j,'initial',1)[0]
            test=step(replay,j,0,seq[:256],k)
            for key in test:
                if key!='seconds': assert json.loads(json.dumps(test[key],allow_nan=False))==hist[0][key],key
            for i,r in enumerate(hist):
                assert r['within']==(r['time']<=30)
                assert not i or hist[i-1]['time']<r['time']
                l=[1,7,13][i%3]; seed=18700000+10000*j+i
                assert (r['offset'],r['seed'],r['layer'])==(256*i,seed,l)
                assert r['zeros']==int((net.codes[l].numpy()==0).sum())
                batch=seq[256*i:256*i+256]
                x,y=prepare(batch)
                assert hashlib.sha256(batch.tobytes()+x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()==r['batch']
                w=net.codes[l].numpy()
                edges,meta=draw(w,l,seed)
                assert all(r[key]==v for key,v in meta.items())
                assert [list(e.tuple()) for e in edges]==r['edges']
                assert all(e.sign in [-1,1] and w[e.v,e.u]==0 for e in edges)
                ids=r.get('pick',[])
                win=r['win']
                d=h=g=0
                receivers=[edges[t].v for t in ids]
                if len(edges)<256:
                    assert r['reason']=='short' and win==256 and not ids
                    short+=1
                else:
                    assert len(edges)==256 and len({tuple(a[:3]) for a in r['edges']})==128
                    width=[8,4][k]
                    assert len(ids)==len({tuple(r['edges'][t][:3]) for t in ids})==width
                    rank=r['rank']
                    assert sorted(t//2 for t in rank)==list(range(128))
                    assert ids==rank[:width]
                    assert r['score']==sorted(r['score'],reverse=True) and np.isfinite(r['score']).all()
                    assert r['suffix']==2*np.count_nonzero(r['delta'])==16
                    assert all(len(r[f])==width for f in ('counts','rescue','gain','loss'))
                    assert np.isfinite(r['gain']).all()
                    for a,b,c in zip(r['counts'],r['rescue'],r['loss']):
                        assert a==b-c and min(b,c)>=0 and b+c<=256
                    pos=best(r,width)
                    assert win==(ids[pos] if pos>=0 else 256)
                    if win==256: assert r['reason']=='reject'
                    else:
                        d,h,g=r['counts'][pos],r['loss'][pos],r['gain'][pos]
                        assert r['reason']==('positive' if d>0 else 'margin')
                        assert list(edges[win].tuple())==r['change']
                advance(net,r)
                details.append(dict(seed=j+187005,method=name,attempt=i+1,layer=l,time=r['time'],cpu=r['cpu'],within=r['within'],
                  reason=r['reason'],win=win,K=len(ids),unique=len({t//2 for t in ids}),fill=r.get('fill',0),
                  distinct=len(set(receivers)),maxshare=max([receivers.count(q)/len(ids) for q in receivers],default=0),
                  count=d,loss=h,margin=g,density_before=1-r['zeros']/r['size'],available=sum(r['zero']),
                  deficit=sum(map(sum,r['deficit'])),prep=r['seconds'][0],select=r['seconds'][1],measure=r['seconds'][2],update=r['seconds'][3]))
    write('attempts.csv',details)
    Path('checks.json').write_text(json.dumps(dict(missing=missing,short=short,attempts=len(details))))
    print('Verified 16 trajectories, 16 first steps replayed,',len(details),'pools, actions, digests, diagnostic indices',short,missing)
def best(r,n):
    t=max(range(n),key=lambda i:(r['counts'][i],r['gain'][i],-r['pick'][i]))
    return t if (r['counts'][t],r['gain'][t])>(0,0) else -1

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
    from steps import stream
    for f,d in read('freeze.json').items(): assert sha(f)==d
    pool=data('split.gz')['pool']
    history=read('history.json')
    audits=set(history['audit_ids']); prior=set(history['prior_ids'])
    rows=[]; intervals=[]; events=[]; hashes={}
    common=[label for label in labels if label not in {r[2] for r in read('checks.json')['missing']}]
    for j in range(8):
        f=f'logits{j:02}.gz'
        hashes[f]=sha(f)
        b=data(f); y=b['y']; doc=logs(j)
        for k,name in enumerate(names):
            a=doc['runs'][name]['steps']
            seq=stream(pool,j,len(a)*256)
            assert np.array_equal(b[name][0],b['T8'][0]) and np.isfinite(b[name]).all()
            zs={int(i):evaluate(z,y) for i,z in zip(b[name+'_idx'],b[name])}
            cuts=doc['diag'][k]
            shared={v for v in cuts.values() if v is not None}
            assert shared==set(zs)
            for level in range(50,251,50):
                gains={u:delta(zs[0],zs[u])['net'] for u in sorted(shared)}
                first=next((u for u in gains if gains[u]>=level),None)
                events.append(dict(seed=j+187005,method=name,target=level,attempt=first,
                    upper=a[first-1]['time'] if first else None,
                    fell=any(gains[u]<level for u in gains if u>first) if first else None))
            curr={}
            for label,v in cuts.items():
                if v is None: continue
                h=a[:v]; ids=set(seq[:v*256])
                accepted=[r for r in h if r['win']<256]
                pos=sum(r['reason']=='positive' for r in h)
                swapped=sum(r['reason']=='margin' and r['loss'][r['pick'].index(r['win'])]>0 for r in accepted)
                ok=[r for r in h if r.get('pick')]
                freq=[np.bincount([r['edges'][q][1] for q in r['pick']]) for r in ok]
                cost=np.array([r['seconds'] for r in h]).reshape(-1,4).sum(0)
                info=dict(n=v,time=h[-1]['time'] if v else 0.,allocated=v*256,unique=len(ids),prior=len(ids&prior),
                    past_audit=len(ids&audits),cycles=v*256//len(pool),
                    select_images=256*sum(bool(r.get('pick')) for r in h),
                    accept_images=256*sum(bool(r.get('pick')) for r in h),
                    nz=len(accepted),positive=pos,margin_swap=swapped,margin_clean=len(accepted)-pos-swapped,
                    reject=sum(r['reason']=='reject' for r in h),short=sum(r['reason']=='short' for r in h),
                    cpu=h[-1]['cpu'] if v else 0.,prep=cost[0],selection=cost[1],measured=cost[2],update=cost[3],
                    base_calls=len(ok),normal=sum(len(r['pick']) for r in ok),offered=256*len(ok),physical=128*len(ok),suffix=sum(r.get('suffix',0) for r in h),
                    fill=sum(r.get('fill',0) for r in h),refill=sum(sum(map(sum,r['deficit'])) for r in h),
                    distinct=sum(int(np.count_nonzero(f)) for f in freq),maxshare=sum(float(f.max()/f.sum()) for f in freq))
                for layer,r0 in zip([1,7,13],a):
                    info['remaining'+str(layer)]=r0['zeros']-sum(r['layer']==layer for r in accepted)
                rescued=np.zeros(len(y),bool);reharm=rescued.copy()
                for u in sorted(shared|{v}):
                    if u>v: break
                    reharm|=rescued&~zs[u][0]
                    rescued|=~zs[0][0]&zs[u][0]
                rows.append(dict(seed=j+187005,method=name,cut=label,reharm=int(reharm.sum()),**info,**delta(zs[0],zs[v])))
                curr[label]=rows[-1]
            for group in groups:
                chosen=[v for v in group if v in common]
                for lo,hi in zip(chosen,chosen[1:]):
                    x,w=curr[lo],curr[hi]
                    changes={key:w[key]-x[key] for key in ('n','time','cpu','positive','margin_swap','margin_clean','nz','reject','allocated','suffix','normal','offered','prep','selection','measured','update','distinct','maxshare','refill','reharm')}
                    movement=delta(zs[cuts[lo]],zs[cuts[hi]])
                    changes['unique_interval']=len(set(seq[256*cuts[lo]:256*cuts[hi]]))
                    for field in ['n','nz']:
                        changes[field+'_speed']=changes[field]/changes['time'] if changes['time'] else None
                    changes['per100']=100*movement['net']/changes['nz'] if changes['nz'] else None
                    intervals.append(dict(seed=j+187005,method=name,start=lo,end=hi,**changes,**movement))
    write('intervals.csv',intervals)
    write('crossings.csv',events)
    write('snapshots.csv',rows)

    def select(name,cut): return [r for r in rows if r['method']==name and r['cut']==cut]
    def vals(name,cut='t30'): return np.array([r['net'] for r in select(name,cut)])
    totals={}
    for name in names:
        totals[name]={}
        for cut in labels:
            rs=select(name,cut)
            if len(rs)!=8: continue
            x=totals[name][cut]={f:sum(r[f] for r in rs)/(len(rs) if f in ['ce','margin','ce_gain','margin_gain'] else 1)
                                for f in rs[0] if f not in ('seed','method','cut')}
            x.update(positive_rate=x['positive']/x['n'] if x['n'] else None,parents=len(rs),rate=x['nz']/x['n'] if x['n'] else None,
                     per100=100*x['net']/x['nz'] if x['nz'] else None)
        print(name,[int(vals(name,c).sum()) for c in totals[name]],vals(name).tolist())
        print(totals[name]['t30'])
    checks=read('checks.json')
    assert all(t in common for t in groups[0])
    coverage={c:{n:[r['seed'] for r in select(n,c)] for n in names} for c in labels}
    comparisons={c:diff(vals('T4',c)-vals('T8',c)) for c in common}
    later={n:vals(n)-vals(n,'t22') for n in names}
    d=comparisons['t30']
    e=diff(later['T4'])
    gates=dict(G0=not checks['short'],G1=d['total']>=40 and d['wtl'][0]>=6 and d['without_max']>0,
        D30positive=d['total']>0,G2=e['total']>0,late4=e,late8=diff(later['T8']),late_diff=diff(later['T4']-later['T8']))
    print(gates)
    Path('results.json').write_text(json.dumps(dict(gates=gates,checks=checks,totals=totals,logits=hashes,
        coverage=coverage,comparisons=comparisons),indent=2,allow_nan=False))
if __name__=='__main__': main()
