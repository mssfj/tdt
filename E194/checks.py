from runner import *
def check(root,d):
    ids=split()['train']
    assert fingerprint()==read('splits.json') and list(map(sha,sorted(Path('raw').glob('train-*'))))==RAW
    data=dataset(ids,d)
    assert (data[1]>=0).sum()==len(ids)
    assert [phase(x) for x in (0,29.999,30,899.99,900,3600)]==[0,0,1,1,2,2]
    for seed in SEEDS:
        a=Historical(seed,ids,d).snapshot();b=Current(seed,ids,d).snapshot()
        assert all(torch.equal(a[k],b[k]) for k in ('codes','scale')) and tensors_size(a)==99954+64
    for i in (0,21119,21120,21121):
        p=PathState(PILOT,ids,d);p.meta['i']=i
        snap=p.snapshot()
        a=Current(PILOT,ids,d,snap);b=Current(PILOT,ids,d,snap)
        r=p.step(data,'S',True);s=a.step(data,'S');c=b.step(data,'C')
        for k in set(r)-{'cost'}:assert r[k]==s[k],k
        for k in set(s)-{'values','accept','old','change','cost'}:assert s[k]==c[k],k
        v=c['values'][c['leader']];assert c['accept']==(v['a_ce']<v['parent'])
        assert torch.equal(a.snapshot()['codes'],p.snapshot()['codes'])
    x,y=get(data,ids[:64]);out=fixtures.all6(x,d,root,PILOT)
    assert len(out)==96
    f=Historical(PILOT,ids,d)
    m=ref.matrices(f.c,f.s)
    oldz=old.model_forward(x,m);new=ref.forward(x,m,.5)
    diff=float((oldz-new).abs().max())
    assert math.isfinite(diff) and torch.equal(new.cpu(),state(PILOT).forward(x.cpu()))
    metrics=metric(f.snapshot(),(x,y),d)
    assert abs(metrics['ce']-float((-new.double().log_softmax(1)[range(len(x)),y]).mean()))<1e-10
    from types import SimpleNamespace
    import textwrap
    raw=Path('history/forward_coordinate_engine_v2.py').read_text()
    source=textwrap.dedent(raw[raw.index('    def run(self):'):raw.index('    def load(')])
    scope=dict(vars(old));exec(source,scope)
    source=Path('history/experiment_v59.py').read_text()
    assert source[source.index('def initial('):].split('\n\n')[0] in Path('base/matched.py').read_text()
    for l in range(16):
        g=sensitivity(f.c,f.s,l,x[:8],y[:8],.05)
        refobj=SimpleNamespace(layer=l,batch=8,codes=f.c,scales=f.s,x=x[:8],y=y[:8],activation='relu',mode='basis',radius=.05,basis=torch.eye(ref.SHAPES[l][0],device=d)[:,None,:])
        _,original=scope['run'](refobj)
        torch.testing.assert_close(g,original,rtol=1e-5,atol=1e-6)
        other=sensitivity(f.c,f.s,l,x[:8],y[:8],.05,81)
        torch.testing.assert_close(g,other,rtol=1e-5,atol=1e-6)
        if l in (0,15):torch.testing.assert_close(g,sensitivity(f.c,f.s,l,x[:8],y[:8],.05,1),rtol=1e-5,atol=1e-6)
        a=ema(f.mem,l,g);base=local(f.c,l)
        costs=torch.stack([torch.where(base>-1,-a,torch.inf),torch.where(base<1,a,torch.inf)],1)
        v,e=costs.min(1);ix=v.argsort(stable=True)[:32];delta=(2*e[ix]-1)*(v[ix]<0)
        rows=proposals(base,*ranked(base,a))
        for k,row in zip(KS,rows):
            want=base.clone();want[ix[:k]]=(want[ix[:k]].long()+delta[:k]).to(torch.int8)
            assert torch.equal(row,want)
    q=choose_rows(f.c,f.s,15,rows,(x,y),(x,y))
    assert q[0]==int(np.argmin(q[2])) and q[1]==(min(q[2])<q[2][0])
    u=torch.ones(2,requires_grad=True)
    ref.ExactIdentitySTE.apply(u,torch.zeros_like(u)).sum().backward()
    assert u.grad.tolist()==[1.,1.]
    from unittest.mock import patch
    import inspect
    # Exercise the same optimizer in eager mode with differentiable CPU sqrt.
    if d=='cpu':
        src=inspect.getsource(ref.norm).split('    if b.is_cuda')[0]+'    return x/torch.sqrt(b)\n'
        mod={'torch':torch};exec(src,mod)
        with patch.object(torch.Tensor,'cuda',lambda x:x),patch.object(ref,'norm',mod['norm']):
            m=ref.STEModel(PILOT,.5,'fixed')
            _,init,scale=m.effective()
            assert torch.equal(init,f.c) and torch.equal(scale,f.s)
            opt=torch.optim.Adam(m.parameters(),lr=.003)
            F.cross_entropy(m(x),y).backward()
            assert all(torch.isfinite(v.grad).all() for v in m.parameters())
            opt.step()
            assert any(not torch.equal(v,w) for v,w in zip(m.parameters(),ref.matrices(init,scale)))
    trial=[]
    if d=='cuda':
        for k in range(3):
            f=Historical(PILOT,ids,d);f.stage=k
            for _ in range(16):
                t=timed(d);a=f.step(data)
                trial.append([k,a['l'],timed(d)-t])
                pulse(root)
    t=timed(d)
    evidence=audit_unit(f.snapshot(),PILOT,'F',900,0,data,ids,d,get(data,ids[:256 if d=='cpu' else 1024]))
    assert len(evidence)==8
    return dict(all6=len(out),legacy_max_abs=diff,pilot_steps=trial,audit_unit=timed(d)-t,peak=peak(d),torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version())
def smoke(root):
    from replay import verify
    from test_ops import tests
    tests(root)
    report=check(root,'cpu')
    ids=split()['train'];data=dataset(ids,'cpu')
    for arm in ['F','S','C','L','R']:
        p=root/f'{PILOT}-{arm}'
        if arm in 'FSC':trajectory(root,PILOT,arm,data,ids,'cpu',mini=True)
        else:trajectory(root,PILOT,arm,data,ids,'cpu',load(root/f'{PILOT}-F/900.pt'),'width',int(arm=='R'),True)
        verify(p,True)
    f=p/'steps.jsonl';original=f.read_text()
    f.write_text(original.replace('"ids":"','"ids":"bad'))
    try:verify(p)
    except AssertionError:pass
    else:raise AssertionError('tampering')
    f.write_text(original)
    fixture=[dict(seed=s,factor=n,arms=[dict(gain_s=0),dict(gain_s=0)]) for n,*_ in FACTORS for s in SEEDS for _ in range(8 if n=='memory' else 16)]
    assert select(fixture)['winner'] is None
    for r in fixture:r['arms'][1]['gain_s']=1
    assert select(fixture)['winner']=='range'
    report.update(operations='PASS mock',E71_original_run_layers=16,cpu='PASS',gpu='BLOCKED_UNTIL_LIVE_PREFLIGHT',science_started=False,deep_replay=['F','S','C','width-0','width-1'],bp='eager Adam STE CPU, differentiable sqrt shim')
    dump(root/'status.json',report);print(json.dumps(report))
