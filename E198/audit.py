"""E198 mssfj. No network access. Paths relative to workspace root."""
import resource, os, sys, hashlib, json, time
from pathlib import Path
cap=8 if sys.argv[1]=='freeze' else 840
resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30))
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
if not __debug__: raise RuntimeError('assertions required')
out=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(x).hexdigest()
def idhash(a):return digest(a.astype('<i8').tobytes())
def save(name,x):
    with (out/name).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def plan():
    # Torch CPU randperm small-n Fisher-Yates using MT19937 uint32 draws.
    a=np.arange(60000,dtype='<i8')
    for i,v in enumerate(np.random.RandomState(5900).randint(2**32,size=59999,dtype='int64')):
        j=i+int(v)%(60000-i);a[i],a[j]=a[j],a[i]
    tr=a[5000:55000]
    for r,n in [(193,5120),(194,7168)]:
        tr=tr[~np.isin(tr,np.random.default_rng([r,0]).choice(tr,n,replace=False))]
    assert len(tr)==37712 and idhash(tr)=='c7432924049823b0e646fd3a89d499369525c8eb0dc3a9489c4826f422d97953'
    units=[];used=set();samples=[]
    for s in [194001,194002,194003]:
        for t in [900,3600]:
            for l in [0,5,10,15]:
                token=[194,1,s,t,l]
                v=tr[np.random.default_rng(token).choice(len(tr),768,replace=False)]
                assert len(set(v))==768
                used.update(v);samples.append(np.split(v,3))
                units.append(dict(seed=s,at=t,layer=l,token=token,parent=f'verified/{s}-F/{t}.pt',ids=idhash(v)))
    pool=tr[~np.isin(tr,list(used))]
    adj=np.random.default_rng([198,0]).choice(pool,512,replace=False)
    assert len(set(adj))==512 and used.isdisjoint(adj)
    return dict(units=units,train=idhash(tr),excluded=len(used),rng=[198,0],adj=adj.tolist(),adj_hash=idhash(adj)),tr,samples
def verdict(groups):
    net=sum(g['adv'] for g in groups)/3
    h,o=[sum(g[k] for g in groups)/3 for k in ['old_harm','ordered_harm']]
    return 'SUPPORT' if len(groups)==3 and all(g['discord'] and g['adv']>0 for g in groups) and net>=1e-4 and h>0 and o<=.75*h else 'STOP'
def fixture():
    g=dict(adv=.0001,old_harm=1.,ordered_harm=.75,discord=1)
    assert verdict([g]*3)=='SUPPORT'
    for key,val in [('adv',0),('old_harm',0),('ordered_harm',.751),('discord',0)]:
        assert verdict([g,g,{**g,key:val}])=='STOP'
    assert verdict([{**g,'adv':.000099}]*3)=='STOP'
def evaluate(p,tr,samples,status):
    sys.path.insert(0,str(Path('E194').resolve()))
    os.chdir('E194')
    import model as m
    torch=m.torch
    assert np.array_equal(m.split()['train'],tr)
    data=m.dataset(tr,'cpu')
    x,_=m.get(data,tr[:64])
    assert len(m.fixtures.all6(x,'cpu',out,m.PILOT))==96
    status['parity']='PASS'
    logs=m.read('../verified/audit/data.json')
    records=[];frozen=[]
    for u,(P,B,G) in zip(p['units'],samples,strict=True):
        s,t,l=u['seed'],u['at'],u['layer']
        z,=[r for r in logs if (r['seed'],r['at'],r['parent'],r['l'],r['factor'])==(s,t,'F',l,'equal_calls')]
        a=z['arms'][1]
        assert a['kind']=='nested' and a['ids']==u['ids']
        parent=m.load('../'+u['parent'])
        c,scale=parent['codes'],parent['scale']
        assert parent['train']==p['train'] and parent['stage']==(1 if t==900 else 2)
        assert parent['code_hash']==m.tracehash(c) and torch.equal(scale,m.ref.initial(s)[1]) and m.sign(c)
        base=m.local(c,l);ix=torch.tensor(a['ix']);target=torch.tensor(a['targets'],dtype=torch.int8)
        assert len(set(ix.tolist()))==len(target)==32 and min(ix)>=0 and max(ix)<len(base)
        assert target.tolist()==a['targets'] and m.sign(target) and (base[ix]-target).abs().max()<=1
        rows=m.proposals(base,ix,target)
        assert all(m.sign(row) and torch.equal(row[ix[:k]],target[:k]) and int((row!=base).sum())<=k for row,k in zip(rows,m.KS))
        q=a['q'];assert m.delta(base,rows[q])==a['changes']
        j,ok,loss,ev=m.choose_rows(c,scale,l,rows,m.get(data,B),m.get(data,G))
        def err(x,y):return max([0.]+[abs(b-d) for b,d in zip(x or [],y or [],strict=True)])
        tie=lambda x:[i for i,v in enumerate(x) if v==min(x)]
        passed=(j==q and tie(loss)==tie(a['losses']) and ok==a['accept'] and
            (ev is None)==(a['ev'] is None) and err(loss,a['losses'])<=1e-6 and err(ev,a['ev'])<=1e-6)
        records.append(dict(**u,B=loss,G=ev,q=j,accept=ok,B_error=err(loss,a['losses']),G_error=err(ev,a['ev']),passed=passed))
        child=c.clone();m.local(child,l).copy_(rows[q])
        frozen.append((c,child,scale,G))
    save('gate.json',records)
    assert all(r['passed'] for r in records)
    status['historical']='PASS'
    for r,(c,child,scale,G) in zip(records,frozen):
        def ce(w,ids):
            x,y=m.get(data,ids)
            return m.objective(torch.cat([m.ref.forward(b,m.ref.matrices(w,scale),.5) for b in x.split(256)]),y)
        changed=not torch.equal(c,child)
        ordered=[ce(w,G) for w in [c,child]] if changed else None
        yes=changed and ordered[1]<ordered[0]
        d=ce(child,p['adj'])-ce(c,p['adj']) if changed else 0.
        r.update(ordered=ordered,ordered_accept=yes,d=d,old_net=d if r['accept'] else 0.,ordered_net=d if yes else 0.)
    groups=[]
    for t in [900,3600]:
        for s in [194001,194002,194003]:
            block=[r for r in records if r['seed']==s and r['at']==t]
            assert len(block)==4
            g=dict(seed=s,at=t,discord=sum(r['accept']!=r['ordered_accept'] for r in block))
            for k in ['old','ordered']:
                v=[r[k+'_net'] for r in block]
                g[k+'_net']=sum(v)/4;g[k+'_harm']=sum(max(x,0) for x in v)/4
                g[k+'_accepted']=sum(r['accept' if k=='old' else 'ordered_accept'] for r in block)
            g['adv']=g['old_net']-g['ordered_net'];groups.append(g)
    save('units.json',records);save('groups.json',groups)
    status.update(decision=verdict(groups[3:]),reason='conditional guard-only',scored=24)
if __name__=='__main__':
    p,tr,samples=plan()
    fixture()
    if sys.argv[1]=='freeze':
        save('plan.json',p)
    elif sys.argv[1]=='run':
        assert p==read(out/'plan.json')
        expected=read(out/'expected.json')
        missing=[k for k in expected if not Path(k).is_file()]
        bad=[k for k,v in expected.items() if k not in missing and digest(Path(k).read_bytes())!=v]
        status=dict(decision='STOP',reason='missing or mismatched inputs',missing=missing,bad=bad,parity='NOT_RUN',historical='NOT_RUN',scored=0,fixture='PASS',numpy=np.__version__)
        try:
            if not missing and not bad:
                status['reason']='gate failure'
                evaluate(p,tr,samples,status)
        finally:
            status.update(cpu=time.process_time(),rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            save('status.json',status)
    else:raise ValueError()
    print(sys.argv[1],time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

