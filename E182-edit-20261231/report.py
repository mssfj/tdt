import numpy as np,json,gzip,io,hashlib,csv
from pathlib import Path
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return json.loads(Path(f).read_bytes())
def data(f): return dict(np.load(io.BytesIO(gzip.decompress(Path(f).read_bytes()))))
def logs(j): return json.loads(gzip.decompress(Path(f'run{j:02}.gz').read_bytes()))
names=['Open','Wide','Edit']

def write(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def verify():
    from steps import draw,p,diagnostic,decision
    for f,d in read('freeze.json').items(): assert sha(f)==d,f
    sp=data('split.gz')
    assert sp['B'].shape==(12,1024) and len(set(sp['B'].flat)|set(sp['pool']))==50000
    details=[]
    for j in range(12):
        doc=logs(j)
        assert diagnostic(doc['runs']['Edit']['steps'])==doc['diag']
        for k,name in enumerate(names):
            net=p.parent(182005+j,'initial',1)[0]
            hist=doc['runs'][name]['steps']
            assert len(hist)>=96 and hist[-1]['time']>=10
            seen={}
            for i,r in enumerate(hist):
                assert net.digest()==r['before'] and r['within']==(r['time']<=10)
                assert not i or hist[i-1]['time']<r['time']
                l=[1,7,13][i%3]; seed=18200000+10000*j+i
                assert (r['offset'],r['seed'],r['layer'])==(256*i,seed,l)
                w=net.codes[l].numpy()
                edges,meta=draw(w,l,seed,k)
                assert all(r[key]==v for key,v in meta.items())
                assert [list(e.tuple()) for e in edges]==r['edges']
                assert all(e.sign in [-1,1] and w[e.v,e.u]==(-e.sign if k==2 and t>=224 else 0) for t,e in enumerate(edges))
                ids=r.get('pick',[])
                win=r['win']
                if len(edges)<256:
                    assert r['reason']=='short' and win==256 and not ids
                else:
                    assert len(edges)==256 and len({tuple(a[:3]) for a in r['edges']})==(144 if k else 128)
                    assert len(ids)==len({tuple(r['edges'][t][:3]) for t in ids})==16
                    assert r['score']==sorted(r['score'],reverse=True)
                    if k==1: assert len(r['reverse'])==32 and sum(e.sign for e in edges[224:])==0
                    c,g=r['counts'],r['gain']
                    h=max(range(16),key=lambda h:(c[h],g[h],-ids[h]))
                    assert win==(ids[h] if (c[h],g[h])>(0,0) else 256)
                    if win==256: assert r['reason']=='reject'
                    else:
                        assert r['reason']==('positive' if c[h]>0 else 'margin')
                        assert r['op']==('delete' if k==2 and win>=224 else 'add')
                        e=edges[win].tuple(); key=e[:3]
                        assert list(e)==r['change'] and r['prior']==seen.get(key)
                        assert r['reverse_action']==bool(key in seen and seen[key][1]==-e[-1])
                        seen[key]=[i,e[-1]]
                        net.commit([e])
                assert net.digest()==r['after']
                d=max(0,len(edges)-224) if k==2 else 0
                sub=sum(t>=224 for t in ids) if k==2 else 0
                details.append(dict(seed=j+182005,method=name,attempt=i+1,layer=l,time=r['time'],within=r['within'],
                  reason=r['reason'],op=r.get('op','none'),old=r.get('old',''),count=c[h] if win<256 else 0,
                  margin=g[h] if win<256 else 0,prior=int(bool(r.get('prior'))),reverse=int(r.get('reverse_action',False)),
                  density_before=1-r['zeros']/r['size'],zero=sum(r['zero']),nonzero=sum(r['nonzero']),
                  deficit=sum(map(sum,r['deficit'])),add_candidates=len(edges)-d,delete_candidates=d,
                  add_submit=len(ids)-sub,delete_submit=sub,prep=r['seconds'][0],select=r['seconds'][1],accept=r['seconds'][2]))
    write('attempts.csv',details)
    print('Verified 36 trajectories and',len(details),'attempts, pools, actions, digests, diagnostic indices')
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
    history=read('history.json')
    audits=set(history['audit_ids']); prior=set(history['prior_ids'])
    rows=[]; diag=[]; hashes={}; layers=[]
    for j in range(12):
        f=f'logits{j:02}.gz'
        hashes[f]=sha(f)
        b=data(f); y=b['y']; doc=logs(j)
        for k,name in enumerate(names):
            a=doc['runs'][name]['steps']
            seq=np.concatenate([np.random.default_rng([182,j,c]).permutation(pool)
                for c in range(1+len(a)*256//len(pool))])
            assert np.array_equal(b[name][0],b['Open'][0]) and np.isfinite(b[name]).all()
            zs={int(i):evaluate(z,y) for i,z in zip(b[name+'_idx'],b[name])}
            cuts={f't{t}':sum(r['time']<=t for r in a) for t in (0,4,10)}
            cuts.update(s48=48,s96=96)
            if k==2:
                for event,i in doc['diag'].items():
                    diag.append(dict(seed=j+182005,event=event,attempt=None if i is None else i+1,
                      within=None if i is None else a[i]['within'],**(dict.fromkeys(delta(zs[0],zs[0])) if i is None else delta(zs[i],zs[i+1]))))
            for label,v in cuts.items():
                h=a[:v]; ids=set(seq[:v*256])
                info=dict(n=v,time=h[-1]['time'] if v else 0.,allocated=v*256,unique=len(ids),prior=len(ids&prior),
                    past_audit=len(ids&audits),cycles=v*256//len(pool),
                    select_images=256*sum(bool(r.get('pick')) for r in h),
                    accept_images=256*sum(bool(r.get('pick')) for r in h))
                for l in [0,1,7,13]:
                    t=[r for r in h if not l or r['layer']==l]
                    delete=sum(r.get('op')=='delete' for r in t)
                    add=sum(r.get('op')=='add' for r in t)
                    d=sum(max(0,len(r['edges'])-224) for r in t) if k==2 else 0
                    q=sum(i>=224 for r in t for i in r.get('pick',[])) if k==2 else 0
                    stats=dict(attempts=len(t),add=add,delete=delete,nz=add-delete,
                        initial_del=sum(r.get('op')=='delete' and not r['prior'] for r in t),
                        added_del=sum(r.get('op')=='delete' and bool(r['prior']) for r in t),
                        reopen=sum(r.get('op')=='add' and bool(r['prior']) for r in t),
                        reverse=sum(r.get('reverse_action',False) for r in t),
                        margin_reverse=sum(r.get('reverse_action',False) and r['reason']=='margin' for r in t),
                        add_margin=sum(r.get('op')=='add' and r['reason']=='margin' for r in t),
                        delete_margin=sum(r.get('op')=='delete' and r['reason']=='margin' for r in t),
                        reject=sum(r['reason']=='reject' for r in t),short=sum(r['reason']=='short' for r in t),
                        refill=sum(sum(map(sum,r['deficit'])) for r in t),
                        add_candidates=sum(len(r['edges']) for r in t)-d,del_candidates=d,
                        add_submit=sum(len(r.get('pick',[])) for r in t)-q,del_submit=q,
                        opposite_better=sum(b1>a1 for r in t for a1,b1 in zip(r.get('actual',[]),r.get('reverse',[]))))
                    if l:
                        base=next(r for r in a if r['layer']==l)
                        layers.append(dict(seed=j+182005,method=name,cut=label,layer=l,
                          density=1-(base['zeros']-stats['nz'])/base['size'],**stats))
                    else: info.update(stats)
                rescued=np.zeros(len(y),bool)
                reharm=rescued.copy()
                for u in sorted(set(cuts.values())):
                    if u>v: break
                    reharm|=rescued&~zs[u][0]
                    rescued|=~zs[0][0]&zs[u][0]
                rows.append(dict(seed=j+182005,method=name,cut=label,reharm=int(reharm.sum()),**info,**delta(zs[0],zs[v])))
    write('snapshots.csv',rows);write('events.csv',diag);write('layers.csv',layers)
    def select(name,cut): return [r for r in rows if r['method']==name and r['cut']==cut]
    def vals(name,cut='t10'): return np.array([r['net'] for r in select(name,cut)])
    totals={}
    for name in names:
        totals[name]={}
        for cut in cuts:
            rs=select(name,cut)
            totals[name][cut]={f:sum(r[f] for r in rs)/(12 if f in ['ce','margin','ce_gain','margin_gain'] else 1)
                                for f in rs[0] if f not in ('seed','method','cut')}
        print(name,[int(vals(name,c).sum()) for c in cuts],vals(name).tolist())
        print(totals[name]['t10'])
    vs={n:diff(vals('Edit')-vals(n)) for n in names[:2]}
    g1=vals('Edit').sum()>0 and all(a['total']>=36 and a['noninferior']>=8 and a['wtl'][0]>a['wtl'][2] and a['without_max']>0 for a in vs.values())
    parents=sum(r['delete']>0 for r in select('Edit','t10'))
    g2=parents>=8 and totals['Edit']['t10']['nz']<totals['Wide']['t10']['nz']
    budget=read('budget.json')
    assert sum(budget.values())<=600 and len(rows)==180
    gates=dict(G0=True,G1=bool(g1),G2=g2,go=bool(g1 and g2),vs=vs,deletion_parents=parents,
      progress={n:diff(vals(n)-vals(n,'t4')) for n in names})
    print(gates,budget)
    Path('results.json').write_text(json.dumps(dict(gates=gates,totals=totals,budget=budget,logits=hashes),indent=2,allow_nan=False))
if __name__=='__main__': main()
