import numpy as np,json,gzip,io,hashlib,csv
from pathlib import Path
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def data(f): return dict(np.load(io.BytesIO(gzip.decompress(Path(f).read_bytes()))))
def logs(j): return json.loads(gzip.decompress(Path(f'run{j:02}.gz').read_bytes()))
names=['Base','Strict','SafeMargin']

def write(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def verify():
    from steps import draw,p,diagnostic,advance,stream,images
    for f,d in read('freeze.json').items(): assert sha(f)==d,f
    sp=data('split.gz')
    allids=set(sp['B'].flat)|set(sp['pool'])
    assert sp['B'].shape==(12,1024) and len(allids)==len({images[i].tobytes() for i in allids})==50000
    details=[]
    for j in range(12):
        doc=logs(j)
        assert diagnostic(doc['runs'])==doc['diag']
        for k,name in enumerate(names):
            net=p.parent(183005+j,'initial',1)[0]
            hist=doc['runs'][name]['steps']
            assert len(hist)>=96 and hist[-1]['time']>=10
            for i,r in enumerate(hist):
                assert r['within']==(r['time']<=10)
                assert not i or hist[i-1]['time']<r['time']
                l=[1,7,13][i%3]; seed=18300000+10000*j+i
                assert (r['offset'],r['seed'],r['layer'])==(256*i,seed,l)
                w=net.codes[l].numpy()
                edges,meta=draw(w,l,seed)
                assert all(r[key]==v for key,v in meta.items())
                assert [list(e.tuple()) for e in edges]==r['edges']
                assert all(e.sign in [-1,1] and w[e.v,e.u]==0 for e in edges)
                ids=r.get('pick',[])
                win=r['win']
                d=h=g=0
                if len(edges)<256:
                    assert r['reason']=='short' and win==256 and not ids and r['virtual']==[256]*3
                else:
                    assert len(edges)==256 and len({tuple(a[:3]) for a in r['edges']})==128
                    assert len(ids)==len({tuple(r['edges'][t][:3]) for t in ids})==16
                    assert r['score']==sorted(r['score'],reverse=True)
                    assert all(len(r[f])==16 for f in ('counts','rescue','gain','loss'))
                    assert np.isfinite(r['gain']).all()
                    options=[[] for _ in range(3)]
                    for a,b,c,m,t in zip(r['counts'],r['rescue'],r['loss'],r['gain'],ids):
                        assert a==b-c and min(b,c)>=0 and b+c<=256
                        for u in range(3):
                            if a>0 or (a==0 and m>0 and (u==0 or (u==2 and c==0))):
                                options[u].append((-a,-m,t))
                    assert r['virtual']==[min(z)[2] if z else 256 for z in options]
                    assert win==r['virtual'][k]
                    if win==256: assert r['reason']=='reject'
                    else:
                        t=ids.index(win)
                        d,h,g=r['counts'][t],r['loss'][t],r['gain'][t]
                        assert r['reason']==('positive' if d>0 else 'margin')
                        assert list(edges[win].tuple())==r['change']
                advance(net,r)
                details.append(dict(seed=j+183005,method=name,attempt=i+1,layer=l,time=r['time'],within=r['within'],
                  reason=r['reason'],win=win,base=r['virtual'][0],strict=r['virtual'][1],safe=r['virtual'][2],
                  count=d,loss=h,margin=g,density_before=1-r['zeros']/r['size'],available=sum(r['zero']),
                  deficit=sum(map(sum,r['deficit'])),prep=r['seconds'][0],select=r['seconds'][1],accept=r['seconds'][2]))
    write('attempts.csv',details)
    print('Verified 36 trajectories and',len(details),'attempts, pools, actions, virtual winners, digests, diagnostic indices')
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
    for j in range(12):
        f=f'logits{j:02}.gz'
        hashes[f]=sha(f)
        b=data(f); y=b['y']; doc=logs(j)
        for k,name in enumerate(names):
            a=doc['runs'][name]['steps']
            seq=stream(pool,j,len(a)*256)
            assert np.array_equal(b[name][0],b['Base'][0]) and np.isfinite(b[name]).all()
            zs={int(i):evaluate(z,y) for i,z in zip(b[name+'_idx'],b[name])}
            cuts={f't{t}':sum(r['time']<=t for r in a) for t in (0,4,10)}
            cuts.update(s48=48,s96=96)
            shared=set(cuts.values())
            match=doc['diag']['cuts'][k]
            if match: cuts['match']=match
            first=doc['diag']['first']
            if first:
                i=first['index']
                r=a[i]
                if r['win']==256: assert np.array_equal(b['pre'],b['fork'+str(k)])
                events.append(dict(seed=j+183005,method=name,attempt=i+1,layer=r['layer'],win=r['win'],
                 **delta(evaluate(b['pre'],y),evaluate(b['fork'+str(k)],y))))
            for label,v in cuts.items():
                h=a[:v]; ids=set(seq[:v*256])
                accepted=[r for r in h if r['win']<256]
                pos=sum(r['reason']=='positive' for r in h)
                swapped=sum(r['reason']=='margin' and r['loss'][r['pick'].index(r['win'])]>0 for r in accepted)
                if label=='match': assert len(accepted)==doc['diag']['matched']
                info=dict(n=v,time=h[-1]['time'] if v else 0.,allocated=v*256,unique=len(ids),prior=len(ids&prior),
                    past_audit=len(ids&audits),cycles=v*256//len(pool),
                    select_images=256*sum(bool(r.get('pick')) for r in h),
                    accept_images=256*sum(bool(r.get('pick')) for r in h),
                    nz=len(accepted),positive=pos,margin_swap=swapped,margin_clean=len(accepted)-pos-swapped,
                    reject=sum(r['reason']=='reject' for r in h),short=sum(r['reason']=='short' for r in h),
                    disagreements=sum(len(set(r['virtual']))>1 for r in h),
                    fallback=sum(r['virtual'][0]!=r['virtual'][2] and r['virtual'][2]<256 for r in h))
                rescued=np.zeros(len(y),bool);reharm=rescued.copy()
                for u in sorted(shared|{v}):
                    if u>v: break
                    reharm|=rescued&~zs[u][0]
                    rescued|=~zs[0][0]&zs[u][0]
                rows.append(dict(seed=j+183005,method=name,cut=label,reharm=int(reharm.sum()),**info,**delta(zs[0],zs[v])))
    write('snapshots.csv',rows)
    if events: write('events.csv',events)
    def select(name,cut): return [r for r in rows if r['method']==name and r['cut']==cut]
    def vals(name,cut='t10'): return np.array([r['net'] for r in select(name,cut)])
    totals={}
    for name in names:
        totals[name]={}
        for cut in ['t0','t4','t10','s48','s96','match']:
            rs=select(name,cut)
            if not rs: continue
            x=totals[name][cut]={f:sum(r[f] for r in rs)/(len(rs) if f in ['ce','margin','ce_gain','margin_gain'] else 1)
                                for f in rs[0] if f not in ('seed','method','cut')}
            x.update(parents=len(rs),rate=x['nz']/x['n'] if x['n'] else None,
                     per100=100*x['net']/x['nz'] if x['nz'] else None)
        print(name,[int(vals(name,c).sum()) for c in totals[name]],vals(name).tolist())
        print(totals[name]['t10'])
    base=totals['Base']['t10']
    gates=dict(G0=True,progress={n:diff(vals(n)-vals(n,'t4')) for n in names},
      safe_vs_strict=diff(vals(names[2])-vals(names[1])),G3={})
    for k,name in enumerate(names[1:],1):
        x=totals[name]['t10']
        a=diff(vals(name)-vals('Base'))
        ok=x['net']>0 and a['total']>=36 and a['noninferior']>=8 and a['wtl'][0]>a['wtl'][2] and a['without_max']>0
        gates['G'+str(k)]=dict(method=name,passed=ok,**a)
        assert base['nz']>0
        gates['G3'][name]=dict(reduction=1-x['nz']/base['nz'],quarter=x['nz']*4<=base['nz']*3,
            passed=a['total']>=-12 and x['nz']*10<=base['nz']*7 and x['harm']<base['harm'])
    print(gates)
    Path('results.json').write_text(json.dumps(dict(gates=gates,totals=totals,logits=hashes),indent=2,allow_nan=False))
if __name__=='__main__': main()
