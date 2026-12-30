import numpy as np,json,gzip,io,hashlib,csv
from pathlib import Path
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def data(f): return dict(np.load(io.BytesIO(gzip.decompress(Path(f).read_bytes()))))
def logs(j): return json.loads(gzip.decompress(Path(f'run{j:02}.gz').read_bytes()))
names=['Base16','Top8']

def write(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def verify():
    from steps import draw,p,diagnostic,advance,stream,images
    for f,d in read('freeze.json').items(): assert sha(f)==d,f
    sp=data('split.gz')
    allids=set(sp['B'].flat)|set(sp['pool'])
    assert sp['B'].shape==(8,1024) and len(allids)==len({images[i].tobytes() for i in allids})==50000
    details=[]
    for j in range(8):
        doc=logs(j)
        assert diagnostic(doc['runs'])==doc['diag']
        for k,name in enumerate(names):
            net=p.parent(184005+j,'initial',1)[0]
            hist=doc['runs'][name]['steps']
            assert len(hist)>=192 and hist[-1]['time']>=22
            for i,r in enumerate(hist):
                assert r['within']==(r['time']<=22)
                assert not i or hist[i-1]['time']<r['time']
                l=[1,7,13][i%3]; seed=18400000+10000*j+i
                assert (r['offset'],r['seed'],r['layer'])==(256*i,seed,l)
                w=net.codes[l].numpy()
                edges,meta=draw(w,l,seed)
                assert all(r[key]==v for key,v in meta.items())
                assert [list(e.tuple()) for e in edges]==r['edges']
                assert all(e.sign in [-1,1] and w[e.v,e.u]==0 for e in edges)
                ids=r.get('pick',[])
                win=r['win']
                d=h=g=extra=0
                pos=vpos=-1
                receivers=[edges[t].v for t in ids]
                if len(edges)<256:
                    assert r['reason']=='short' and win==256 and not ids
                else:
                    assert len(edges)==256 and len({tuple(a[:3]) for a in r['edges']})==128
                    width=[16,8][k]
                    assert len(ids)==len({tuple(r['edges'][t][:3]) for t in ids})==width
                    assert r['score']==sorted(r['score'],reverse=True)
                    assert all(len(r[f])==width for f in ('counts','rescue','gain','loss','score'))
                    assert np.isfinite(r['gain']).all()
                    for a,b,c in zip(r['counts'],r['rescue'],r['loss']):
                        assert a==b-c and min(b,c)>=0 and b+c<=256
                    pos=best(r,len(ids)); vpos=best(r,8)
                    assert win==(ids[pos] if pos>=0 else 256)
                    if win==256: assert r['reason']=='reject'
                    else:
                        d,h,g=r['counts'][pos],r['loss'][pos],r['gain'][pos]
                        assert r['reason']==('positive' if d>0 else 'margin')
                        assert list(edges[win].tuple())==r['change']
                    extra=d-(r['counts'][vpos] if vpos>=0 else 0)
                    assert extra>=0
                advance(net,r)
                details.append(dict(seed=j+184005,method=name,attempt=i+1,layer=l,time=r['time'],within=r['within'],
                  period='early' if i<96 else 'middle' if i<192 else 'extended',
                  reason=r['reason'],win=win,rank=pos+1,prefix=ids[vpos] if vpos>=0 else 256,
                  extra=extra,tail=int(pos>=8),distinct=len(set(receivers)),maxshare=max([receivers.count(q)/len(ids) for q in receivers],default=0),
                  count=d,loss=h,margin=g,density_before=1-r['zeros']/r['size'],available=sum(r['zero']),
                  deficit=sum(map(sum,r['deficit'])),prep=r['seconds'][0],select=r['seconds'][1],accept=r['seconds'][2]))
    write('attempts.csv',details)
    summary=[]
    for n in names:
        for l in (1,7,13):
            for period in ('early','middle','extended'):
                a=[r for r in details if r['method']==n and r['layer']==l and r['period']==period and r['within']]
                if a:
                    summary.append(dict(method=n,layer=l,period=period,trials=len(a),
                        **{key:sum(r[key] for r in a) for key in ('tail','extra','count','reject_count') if key!='reject_count'},
                        positive=sum(r['reason']=='positive' for r in a),margin=sum(r['reason']=='margin' for r in a),
                        reject=sum(r['reason']=='reject' for r in a),short=sum(r['reason']=='short' for r in a),
                        receivers=np.mean([r['distinct'] for r in a]),maxshare=np.mean([r['maxshare'] for r in a])))
    write('periods.csv',summary)
    print('Verified 16 trajectories and',len(details),'attempts, pools, actions, digests, diagnostic indices')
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
    cy=np.concatenate([data(f'logits{j:02}.gz')['y'] for j in range(8)])
    for j in range(8):
        f=f'logits{j:02}.gz'
        hashes[f]=sha(f)
        b=data(f); y=b['y']; doc=logs(j)
        for k,name in enumerate(names):
            a=doc['runs'][name]['steps']
            seq=stream(pool,j,len(a)*256)
            assert np.array_equal(b[name][0],b['Base16'][0]) and np.isfinite(b[name]).all()
            zs={int(i):evaluate(z,y) for i,z in zip(b[name+'_idx'],b[name])}
            cuts=doc['diag'][k]
            shared={v for key,v in cuts.items() if key[0]!='m'}
            if read('bench.json')['common']:
                events.append(dict(seed=j+184005,method=name,**delta(evaluate(b['initial'],cy),evaluate(b[name+'_final'],cy))))
            for label,v in cuts.items():
                if v is None: continue
                h=a[:v]; ids=set(seq[:v*256])
                accepted=[r for r in h if r['win']<256]
                pos=sum(r['reason']=='positive' for r in h)
                swapped=sum(r['reason']=='margin' and r['loss'][r['pick'].index(r['win'])]>0 for r in accepted)
                ok=[r for r in h if r.get('pick')]
                freq=[np.bincount([r['edges'][q][1] for q in r['pick']]) for r in ok]
                alt=[best(r,8) for r in ok]
                def inc(r,i): return r['counts'][i] if i>=0 else 0
                af=[r['pick'].index(r['win']) if r['win']<256 else -1 for r in ok]
                info=dict(n=v,time=h[-1]['time'] if v else 0.,allocated=v*256,unique=len(ids),prior=len(ids&prior),
                    past_audit=len(ids&audits),cycles=v*256//len(pool),
                    select_images=256*sum(bool(r.get('pick')) for r in h),
                    accept_images=256*sum(bool(r.get('pick')) for r in h),
                    nz=len(accepted),positive=pos,margin_swap=swapped,margin_clean=len(accepted)-pos-swapped,
                    reject=sum(r['reason']=='reject' for r in h),short=sum(r['reason']=='short' for r in h),
                    tail=sum(t>=8 for t in af),same_edge=sum(t>=0 and t==w for t,w in zip(af,alt)),
                    both_reject=sum(t==w==-1 for t,w in zip(af,alt)),
                    p_net=sum(inc(r,t) for r,t in zip(ok,af)),
                    extra=sum(inc(r,t)-inc(r,w) for r,t,w in zip(ok,af,alt)),
                    distinct=sum(int(np.count_nonzero(f)) for f in freq),maxshare=sum(float(f.max()/f.sum()) for f in freq))
                rescued=np.zeros(len(y),bool);reharm=rescued.copy()
                for u in sorted(shared|{v}):
                    if u>v: break
                    reharm|=rescued&~zs[u][0]
                    rescued|=~zs[0][0]&zs[u][0]
                rows.append(dict(seed=j+184005,method=name,cut=label,reharm=int(reharm.sum()),**info,**delta(zs[0],zs[v])))
    write('snapshots.csv',rows)
    if events: write('common.csv',events)
    def select(name,cut): return [r for r in rows if r['method']==name and r['cut']==cut]
    def vals(name,cut='t22'): return np.array([r['net'] for r in select(name,cut)])
    totals={}
    for name in names:
        totals[name]={}
        for cut in ['t0','t10','t22','s96','s192','m10','m22']:
            rs=select(name,cut)
            if not rs: continue
            x=totals[name][cut]={f:sum(r[f] for r in rs)/(len(rs) if f in ['ce','margin','ce_gain','margin_gain'] else 1)
                                for f in rs[0] if f not in ('seed','method','cut')}
            x.update(parents=len(rs),rate=x['nz']/x['n'] if x['n'] else None,
                     per100=100*x['net']/x['nz'] if x['nz'] else None)
        print(name,[int(vals(name,c).sum()) for c in totals[name]],vals(name).tolist())
        print(totals[name]['t22'])
    base,top=names
    a=diff(vals(top)-vals(base))
    q=totals[top]['t22']['n']/totals[base]['t22']['n']
    den=totals[base]['s192']['net']
    qual=totals[top]['s192']['net']/den if den>0 else None
    gates=dict(G0=True,G1=dict(passed=totals[top]['t22']['net']>0 and a['total']>=24 and a['noninferior']>=6 and a['wtl'][0]>a['wtl'][2] and a['without_max']>0,**a),
        G2=dict(speed=q,quality=qual,passed=(q>=1.25 and qual>=.9) if den>0 else None),G3={})
    for n in names:
        gates['G3'][n]={}
        for x,y in [('t10','t22'),('s96','s192')]:
            z=diff(vals(n,y)-vals(n,x))
            gates['G3'][n][y]=dict(passed=z['total']>0 and z['noninferior']>=6,**z)
    if events:
        delta_common=diff(np.array([r['net'] for r in events if r['method']==top])-np.array([r['net'] for r in events if r['method']==base]))
        gates['common']=dict(mean=delta_common['total']/8,**delta_common)
    for cut in ['m10','m22']:
        assert [r['nz'] for r in select(top,cut)]==[r['nz'] for r in select(base,cut)]
    print(gates)
    Path('results.json').write_text(json.dumps(dict(gates=gates,totals=totals,logits=hashes),indent=2,allow_nan=False))
if __name__=='__main__': main()
