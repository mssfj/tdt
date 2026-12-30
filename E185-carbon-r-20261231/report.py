import numpy as np,json,gzip,io,hashlib,csv
from pathlib import Path
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def data(f): return dict(np.load(io.BytesIO(gzip.decompress(Path(f).read_bytes()))))
def logs(j): return json.loads(gzip.decompress(Path(f'run{j:02}.gz').read_bytes()))
names=['T','Q','U']

def write(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def verify():
    from steps import draw,p,diagnostic,advance,stream,images,quota,uniform,step
    for f,d in read('freeze.json').items(): assert sha(f)==d,f
    sp=data('split.gz')
    allids=set(sp['B'].flat)|set(sp['pool'])
    assert sp['B'].shape==(8,1024) and len(allids)==len({images[i].tobytes() for i in allids})==50000
    assert sha('split.gz')==read('B.json')['ids']
    assert hashlib.sha256(sp['B'].tobytes()).hexdigest()==read('B.json')['B']
    details=[];missing=[];short=0
    for j in range(8):
        doc=logs(j)
        assert diagnostic(doc['runs'])==doc['diag']
        histories=[doc['runs'][n]['steps'] for n in names]
        for i,rr in enumerate(zip(*histories)):
            assert len({r['batch'] for r in rr})==len({tuple(r['vs']) for r in rr})==1
            if not i: assert rr[0]['edges']==rr[1]['edges']==rr[2]['edges']
        for k,name in enumerate(names):
            missing.extend([[185005+j,name,c] for c,v in doc['diag'][k].items() if v is None])
            net=p.parent(185005+j,'initial',1)[0]
            hist=doc['runs'][name]['steps']
            assert hist[-1]['time']>=16 and hist[-2]['time']<16
            seq=stream(sp['pool'],j,len(hist)*256)
            replay=p.parent(185005+j,'initial',1)[0]
            test=step(replay,j,0,seq[:256],k)
            for key in test:
                if key!='seconds': assert json.loads(json.dumps(test[key],allow_nan=False))==hist[0][key],key
            for i,r in enumerate(hist):
                assert r['within']==(r['time']<=16)
                assert not i or hist[i-1]['time']<r['time']
                l=[1,7,13][i%3]; seed=18500000+10000*j+i
                assert (r['offset'],r['seed'],r['layer'])==(256*i,seed,l)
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
                    assert len(ids)==len({tuple(r['edges'][t][:3]) for t in ids})==8
                    if k==2:
                        picked,fill=uniform(r['edges'],r['vs'],j,i)
                        assert r['suffix']==0 and 'score' not in r and 'rank' not in r
                    else:
                        rank=r['rank']
                        assert sorted(t//2 for t in rank)==list(range(128))
                        picked,fill=quota(r['edges'],rank) if k else (np.array(rank[:8]),0)
                        assert r['score']==sorted(r['score'],reverse=True) and np.isfinite(r['score']).all()
                        assert r['suffix']==2*np.count_nonzero(r['delta'])
                    assert picked.tolist()==ids and r['fill']==fill
                    if k: assert len(set(receivers))==8-fill
                    assert all(len(r[f])==8 for f in ('counts','rescue','gain','loss'))
                    assert np.isfinite(r['gain']).all()
                    for a,b,c in zip(r['counts'],r['rescue'],r['loss']):
                        assert a==b-c and min(b,c)>=0 and b+c<=256
                    pos=best(r,8)
                    assert win==(ids[pos] if pos>=0 else 256)
                    if win==256: assert r['reason']=='reject'
                    else:
                        d,h,g=r['counts'][pos],r['loss'][pos],r['gain'][pos]
                        assert r['reason']==('positive' if d>0 else 'margin')
                        assert list(edges[win].tuple())==r['change']
                advance(net,r)
                details.append(dict(seed=j+185005,method=name,attempt=i+1,layer=l,time=r['time'],cpu=r['cpu'],within=r['within'],
                  reason=r['reason'],win=win,K=len(ids),unique=len({t//2 for t in ids}),fill=r.get('fill',0),
                  distinct=len(set(receivers)),maxshare=max([receivers.count(q)/len(ids) for q in receivers],default=0),
                  count=d,loss=h,margin=g,density_before=1-r['zeros']/r['size'],available=sum(r['zero']),
                  deficit=sum(map(sum,r['deficit'])),prep=r['seconds'][0],select=r['seconds'][1],measure=r['seconds'][2],update=r['seconds'][3]))
    write('attempts.csv',details)
    Path('checks.json').write_text(json.dumps(dict(missing=missing,short=short,attempts=len(details))))
    print('Verified 24 trajectories, 24 first steps replayed,',len(details),'pools, actions, digests, diagnostic indices',short,missing)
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
    rows=[]; events=[]; hashes={}
    for j in range(8):
        f=f'logits{j:02}.gz'
        hashes[f]=sha(f)
        b=data(f); y=b['y']; doc=logs(j)
        for k,name in enumerate(names):
            a=doc['runs'][name]['steps']
            seq=stream(pool,j,len(a)*256)
            assert np.array_equal(b[name][0],b['T'][0]) and np.isfinite(b[name]).all()
            zs={int(i):evaluate(z,y) for i,z in zip(b[name+'_idx'],b[name])}
            cuts=doc['diag'][k]
            shared={v for v in cuts.values() if v is not None}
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
                    base_calls=len(ok),normal=8*len(ok),suffix=sum(r.get('suffix',0) for r in h),
                    fill=sum(r.get('fill',0) for r in h),refill=sum(sum(map(sum,r['deficit'])) for r in h),
                    distinct=sum(int(np.count_nonzero(f)) for f in freq),maxshare=sum(float(f.max()/f.sum()) for f in freq))
                rescued=np.zeros(len(y),bool);reharm=rescued.copy()
                for u in sorted(shared|{v}):
                    if u>v: break
                    reharm|=rescued&~zs[u][0]
                    rescued|=~zs[0][0]&zs[u][0]
                rows.append(dict(seed=j+185005,method=name,cut=label,reharm=int(reharm.sum()),**info,**delta(zs[0],zs[v])))
    write('snapshots.csv',rows)

    def select(name,cut): return [r for r in rows if r['method']==name and r['cut']==cut]
    def vals(name,cut='t16'): return np.array([r['net'] for r in select(name,cut)])
    totals={}
    for name in names:
        totals[name]={}
        for cut in ['t0','t8','t16','s72','s144','a128']:
            rs=select(name,cut)
            if len(rs)!=8: continue
            x=totals[name][cut]={f:sum(r[f] for r in rs)/(len(rs) if f in ['ce','margin','ce_gain','margin_gain'] else 1)
                                for f in rs[0] if f not in ('seed','method','cut')}
            x.update(positive_rate=x['positive']/x['n'] if x['n'] else None,parents=len(rs),rate=x['nz']/x['n'] if x['n'] else None,
                     per100=100*x['net']/x['nz'] if x['nz'] else None)
        print(name,[int(vals(name,c).sum()) for c in totals[name]],vals(name).tolist())
        print(totals[name]['t16'])
    checks=read('checks.json')
    g0=not checks['short'] and not checks['missing']
    gates={'G0':g0}
    for n in ['Q','T']:
        a=diff(vals(n)-vals('U'))
        extra=diff(vals(n,'a128')-vals('U','a128')) if all('a128' in totals[m] for m in [n,'U']) else None
        ok=a['total']>=96 and a['wtl'][0]>=6 and a['without_max']>0 and extra['total']>0 if extra else None
        gates['G1'+n]=dict(passed=ok,**a,at128=extra)
        progress=diff(vals(n)-vals(n,'t8'))
        ok=progress['total']>0 and progress['noninferior']>=6
        ratio=None
        if n=='Q':
            if all('s144' in totals[m] for m in ['T','Q']) and totals['T']['s144']['net']>0:
                ratio=totals['Q']['s144']['net']/totals['T']['s144']['net']
                ok=ok and ratio>=.95
            else: ok=None
        gates['G3'+n]=dict(passed=ok,**progress,ratio144=ratio)
    a=diff(vals('Q')-vals('T'))
    q,t=[totals[n]['t16']['per100'] for n in ['Q','T']]
    ok=a['total']>=80 and a['wtl'][0]>=6 and a['without_max']>0 and q>=t if q!=None and t!=None and t>0 else None
    gates['G2']=dict(passed=ok,**a,Q100=q,T100=t)
    policy='HOLD'
    if g0:
        if all(gates[n]['passed'] for n in ['G1Q','G2','G3Q']): policy='Q'
        elif gates['G1T']['passed'] and gates['G3T']['passed']: policy='T'
    print(gates,policy)
    Path('results.json').write_text(json.dumps(dict(gates=gates,policy=policy,checks=checks,totals=totals,logits=hashes),indent=2,allow_nan=False))
if __name__=='__main__': main()
