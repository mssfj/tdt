from ordered import linear as linear_ordered
from core import *
from itertools import permutations
from network import quant,norm

def equality(x,y):
    torch.testing.assert_close(x,y,atol=2e-5,rtol=2e-5)
def tail(net,out,l,tr):
    """Inspect pre-A8 inputs of a suffix when injected order changes rounding."""
    a={}
    def lin(z,i):
        a[i]=z
        return linear_ordered(quant(z),net._mats[i])
    if l==15:return a
    if not l:h=out
    else:
        b=residual(l)
        h=tr['residuals'][b]+.5*(lin(F.relu(out),l+1) if l%2 else out)
    for b in range((l+1)//2,7):
        h=h+.5*lin(F.relu(lin(norm(h),1+2*b)),2+2*b)
    lin(norm(h),15)
    return a
def inject_check(net,tr,l,v,u,dw,actual,exact):
    out=tr['outputs'][l].clone()
    out[:,v]+=tr['inputs'][l][:,u]*net.scales[l]*dw
    z=net.suffix(out,l,tr)
    bad=~torch.isclose(z,actual,atol=2e-5,rtol=2e-5).all(1)
    details=[]
    if bad.any():
        pre=tail(net,out,l,tr)
        def scaled(x):return x/(x.abs().amax(1,keepdim=True)/torch.full_like(x[:,:1],127)).clamp_min(torch.finfo(torch.float32).tiny)
        for j in bad.nonzero().flatten().tolist():
            for layer,h in pre.items():
                p,q=scaled(h[j:j+1]),scaled(exact['prequant'][layer][j:j+1])
                flag=p.round()!=q.round()
                if flag.any():
                    assert float((p-q).abs().max())<=.002
                    assert ((p[flag]-p[flag].floor()-.5).abs()<=.002).all()
                    details.append([j,layer,p[flag].tolist(),q[flag].tolist()])
                    break
            else: raise AssertionError(('no boundary',l,j))
    return dict(max_abs=float((z-actual).abs().max()),boundary=details)
def all6(x,d,outdir,seed=0):
    net=state(seed,d);rows=[]
    for l in range(16):
        b=residual(l)
        assert b==([None]+[q for q in range(7) for _ in range(2)]+[None])[l]
        tr=net.forward(x,True)
        assert torch.equal(net.suffix(tr['outputs'][l],l,tr),tr['logits'])
        for old,t in permutations([-1,0,1],2):
            hot=tr['inputs'][l].abs().amax(0)>0
            v,u=((net.codes[l]==old)&hot).nonzero()[0].tolist()
            e=(l,v,u,t)
            before=flat(net).clone();version=net.version
            expect=before.clone();expect[ref.OFF[l]+v*ref.SHAPES[l][1]+u]=t
            with temporary(net,[e]):
                actual=net.forward(x,True)
                assert torch.equal(flat(net),expect)
                z=ref.forward(x,ref.matrices(expect,net.scales),.5)
                assert torch.equal(actual['logits'],z)
                exact=linear_ordered(tr['inputs'][l],net._mats[l])
            assert version==net.version and torch.equal(before,flat(net))
            assert all(torch.equal(p,q) for p,q in zip(net._mats,ref.matrices(before,net.scales)))
            assert torch.equal(net.suffix(exact,l,tr),z)
            if d=='cuda':
                oracle=state(seed)
                with temporary(oracle,[e]):reference=oracle.forward(x.cpu())
                try:equality(z.cpu(),reference)
                except AssertionError:
                    save(outdir/'all6-mismatch.pt',dict(edge=e,device=z.cpu(),cpu=reference,recheck=ref.forward(x.cpu(),ref.matrices(expect.cpu(),oracle.scales),.5)))
                    raise
            rows.append(dict(l=l,edge=e,old=old,delta=t-old,**inject_check(net,tr,l,v,u,t-old,z,actual)))
            test=state(seed,d)
            commit(test,e)
            assert test.version==1 and torch.equal(flat(test),expect) and torch.equal(test.forward(x),z)
            try:test.suffix(exact,l,tr)
            except RuntimeError:pass
            else:raise AssertionError('stale trace')
    return rows
def run_case(c,x,y,ids,l,phase,k,d,buf,seed=0):
    net=state(seed,d,c)
    debug={}
    row=trial(net,x.to(d),y.to(d),ids,l,phase>0,seed,l+16*phase,k,buf,debug)
    scores=debug['score']
    edges=debug['edges']
    order=sorted(range(len(edges)),key=lambda t:(-scores[t],t))
    ranked={}
    for q in order:ranked.setdefault(edges[q][:3],q)
    debug['order']=list(ranked.values())
    assert row['pick']==debug['order'][:k] and len(row['pick'])==k
    base=debug['base'];measured=debug['measured']
    def m(z):
        w=z.clone(); w[torch.arange(256),y]=-torch.inf
        return (z[torch.arange(256),y]-w.max(1).values).double().numpy()
    dec=[(0,0.,1,None)]
    for j,q in enumerate(row['pick']):
        h=measured[j]
        count=int((h.argmax(1)==y).sum()-(base.argmax(1)==y).sum())
        gain=float((m(h)-m(base)).mean())
        assert count==row['count'][j] and gain==row['g'][j]
        dec.append((count,gain,-q,q))
    win=max(dec)[-1]
    assert win==row['win']
    expected=c.clone()
    if win!=None:
        _,v,u,t=edges[win]
        expected[ref.OFF[l]+v*ref.SHAPES[l][1]+u]=t
    assert torch.equal(flat(net).cpu(),expected)
    debug['codes']=expected
    return row,debug
def basics():
    assert ref.N==99954 and len(ref.SHAPES)==16
    net=state(0);w=int(net.codes[0][0,0]);e=(0,0,0,1 if w!=1 else -1)
    digest=net.digest()
    for edges in [[e,e],[(0,0,0,w)],[(0,0,0,2)],[(0,0,-1,1)]]:
        try:
            with temporary(net,edges):pass
        except ValueError:pass
        else:raise AssertionError('illegal')
    try:
        with temporary(net,[e]):raise ArithmeticError()
    except ArithmeticError:pass
    assert net.digest()==digest and net.version==0
    assert choose([3,1],[0,0],[0.,0.]) is None and choose([3,1],[1,1],[0,0])==1
    assert choose([5],[0],[.1])==5 and choose([5],[-1],[999]) is None
    assert rank(np.zeros(256),2,4)==[0,2] and rank(np.zeros(256),0,4)==[]
    assert not unlock(128,[1]*61+[0]*138,0,16,False) and unlock(128,[1]*61+[0]*139,0,16,False)
    assert not unlock(128,[1]*60+[0]*140,479,16,False) and unlock(128,[],480,16,False)
    assert unlock(127,[],0,None,False) and unlock(256,[],0,None,True)
    assert status([1.]*50,400,16,0)=='RUN' and status([1.]*51,319,16,0)=='RUN'
    assert status([0.]*51,320,16,1)=='CONVERGED' and status([1.]*51,320,16,7200)=='BUDGET'
    assert status([1/(i+1) for i in range(241)],4000,16,3000)=='BUDGET'
    assert k_n([.005,.005],{4:[1,1]})==(4,32) and k_n([.001,.01],{8:[1,1]})==(8,32)
    assert k_n([0,.02],{4:[0,0]})==(4,16)
    s=Stream(np.arange(50000),0)
    assert sorted(s.layer(i) for i in range(16))==list(range(16))
    assert len(set(np.concatenate([s.batch(i) for i in range(196)])[:50000]))==50000
def fixtures(d,out):
    basics()
    im,labels,sets=data()
    ids=sets['pilot'][:256];x,y=prepare(im,labels,ids)
    assert len(set(np.concatenate([sets[k] for k in ['pilot','audit','val','diagnostic']])))==60000
    assert len({hashbuf(im[i].tobytes()) for i in sets['train']})==50000
    hist=ROOT.parent/'E187-fixed30-20261231'
    history=read(hist/'history.json')
    audits=set(history['audit_ids'])|set(np.load(io.BytesIO(gzip.decompress((hist/'split.gz').read_bytes())))['B'].flat)
    report=dict(sha=RAW,torch=str(torch.__version__),device=d,ids={k:hashbuf(v.tobytes()) for k,v in sets.items()},
       historical_audit=len(audits&set(sets['audit'])),historical_selection=5000,initial={},cases=[])
    for seed in [0,1,2]+SEEDS:
        c,scale=ref.initial(seed); net=state(seed,d)
        assert torch.equal(flat(net).cpu(),c) and torch.equal(net.scales.cpu(),scale)
        assert torch.equal(net.forward(x.to(d)),ref.forward(x.to(d),ref.matrices(c.to(d),scale.to(d)),.5))
        if seed in SEEDS:assert net.digest() not in history['digests']+history['prior']
        report['initial'][seed]=net.digest()
    report['transitions']=all6(x.to(d),d,out)
    print('full/suffix, rollback and commits',len(report['transitions']),flush=True)
    buf=Buffers(d);cpu=Buffers('cpu')
    z=state(0,d);z.codes[15].fill_(1);z.codes[15][0,:2]=0;z._mats[15]=z.codes[15].float()*z.scales[15]
    row=trial(z,x.to(d),y.to(d),ids,15,False,0,0,8,buf)
    assert row['physical']==len(row['pick'])==2
    z.codes[15].fill_(1);z._mats[15]=z.codes[15].float()*z.scales[15]
    assert trial(z,x.to(d),y.to(d),ids,15,False,0,0,8,buf)['change'] is None
    # Independent per-receiver non-batched +/- reference at each layer.
    if d=='cpu':
        net=state(0);tr=net.forward(x,True)
        for l in range(16):
            w=net.codes[l].numpy()
            draw=pool(w,l,True,rng(0,2,l))
            pick,score,ix,tau,delta,z=proxy(net,tr,y,ids,l,w,draw,cpu,8)
            for g,v in enumerate(draw[0]):
                for j,sign in enumerate([-1,1]):
                    response=net.inject(tr,l,v,torch.full((256,),float(sign*delta[g])))
                    equality(response[ix],z[g*2+j])
            _,edges,groups,_=draw
            scores=[]
            m=margin(tr['logits'],y).double().numpy()
            for index,(_,v,u,t) in enumerate(edges):
                g=groups[index]
                dz=(tr['inputs'][l][ix,u]*net.scales[l]*int(t-w[v,u])).double().numpy()
                if not delta[g]:scores.append(0.);continue
                response=np.array([margin(logit,y[ix]).double().numpy() for logit in z[2*g:2*g+2]])
                actual=response[(dz>0).astype(int),np.arange(64)]
                pred=m[ix]+abs(dz)*((actual-m[ix])/delta[g])
                scores.append(float((np.clip(pred,-tau,tau)-m[ix]).sum()))
            np.testing.assert_allclose(scores,score,rtol=0,atol=1e-10)
        print('PASS scalar suffix and independent BClip displacement scores, all layers')
    for phase in range(3):
        c=ref.initial(0)[0]
        if phase:
            zero=(c==0).nonzero().flatten()[::4-phase]
            c[zero]=torch.where(zero%2==0,1,-1).to(torch.int8)
        for l in range(16):
            for k in (4,8):
                a,aa=run_case(c,x,y,ids,l,phase,k,'cpu',cpu)
                b,bb=run_case(c,x,y,ids,l,phase,k,d,buf)
                try:
                    for key in ['base','suffix','measured']:equality(aa[key],bb[key])
                    assert aa['edges']==bb['edges'] and np.array_equal(aa['ix'],bb['ix'])
                    assert aa['order']==bb['order'] and a['win']==b['win'] and a['count']==b['count']
                    assert torch.equal(aa['codes'],bb['codes'])
                except (AssertionError,RuntimeError):
                    again,cc=run_case(c,x,y,ids,l,phase,k,'cpu',cpu)
                    save(out/'mismatch.pt',dict(cpu=aa,device=bb,recheck=cc,decisions=[a,b,again],state=c,ids=ids.tolist()))
                    raise
                report['cases'].append(dict(phase=phase,l=l,k=k,pick=b['pick'],win=b['win'],count=b['count'],codes=hashbuf(bb['codes'].numpy().tobytes())))
        print('checked phase',phase,flush=True)
    if d=='cuda':
        def usage():
            sync(d)
            stats=torch.cuda.memory_stats()
            return [torch.cuda.memory_allocated(),stats['num_alloc_retries'],stats['num_ooms']]
        report['memory']=[usage()]
        for _ in range(3):
            for l in range(16):run_case(c,x,y,ids,l,phase,8,d,buf)
            report['memory'].append(usage())
        assert all(m[0]<=report['memory'][0][0]+2**26 and m[1:]==[0,0] for m in report['memory'])
    if d=='cpu':
        from stages import Run,replay,evaluate,write
        import tempfile
        xy=(torch.zeros(60000,90),torch.full((60000,),-1,dtype=torch.long))
        train=sets['pilot']
        xy[0][train],xy[1][train]=prepare(im,labels,train)
        assert (xy[1][sets['audit']]==-1).all()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            run=Run(SEEDS[0],4,train,'cpu',16)
            with (p/'test.log').open('w') as log:
                for i in range(16):
                    r=run.step(xy);write(log,r)
            start=run.net.digest()
            assert replay(SEEDS[0],p/'test.log',16,'cpu').digest()==start
            save(p/'checkpoint.pt',run.pack())
            restored=Run(SEEDS[0],4,train,'cpu',16,torch.load(p/'checkpoint.pt',weights_only=True))
            a,b=run.step(xy),restored.step(xy)
            assert run.net.digest()==restored.net.digest()
            assert all(a[q]==b[q] for q in a if not q.endswith('_s'))
            restored.i=480
            accepted=any(restored.step(xy)['change'] for _ in range(16))
            assert accepted and restored.diag==30 and all(restored.edit)
            report['restart']=dict(equivalent=True,after16=start,forced=restored.edit,diagnostic=restored.diag)
        with open(out/'pilot_ids.npy','wb') as f:np.save(f,np.concatenate([sets['audit'],sets['pilot']]))
        prior=read(hist/'selection-history.json')
        assert all(v['id']==v['raw']==v['total'] for v in prior.values())
        report['selection_history']=sha(hist/'selection-history.json')
        print('PASS restart, 16 layers, stream replay, force 30N, separate train diagnostic')
    report['pass']=True
    dump(out/(d+'.json'),report)
    print('PASS',len(report['cases']),'rank and decision fixtures; pilot history',report['historical_audit'])
