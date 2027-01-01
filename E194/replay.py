from runner import *
def verify(p,deep=False):
    info=read(p/'info.json')
    seed=info['seed'];arm=info['arm'];ids=split()['train']
    a=load(p/'0.pt');c=a['codes'].clone()
    init,sc=ref.initial(seed)
    assert torch.equal(sc,a['scale']) and sign(c)
    if arm in 'FSCP':assert torch.equal(c,init)
    if arm=='P':
        rates=read('lr.json')[SEEDS.index(seed)]
        gen=np.random.default_rng(seed+100000)
        for j,r in enumerate(rates,1):
            b=load(p/f'{j}.pt')
            assert b['lr']==r and b['order']==h(gen.permutation(ids)) and b['i']==j*(len(ids)//128) and sign(b['codes']) and torch.equal(sc,b['scale']) and tracehash(b['codes'])==b['code_hash']
        st=load(p/'optimizer.bin')
        assert torch.equal(torch.cat([(st['params'][f'latent.{l}']/sc[l]).round().clamp(-1,1).flatten().to(torch.int8) for l in range(16)]),b['codes'])
        return
    clocks=defaultdict(list)
    for f in p.glob('*.pt'):
        b=load(f);clocks[b.get('i',b.get('meta',{}).get('i'))].append(f)
    stream=Stream(ids,seed)
    gen=np.random.default_rng(745000+seed)
    current=arm in ('S','C')
    if current:meta=a['meta']
    first=0 if current else a['i']
    if info['side'] is not None:
        old=load(p.parent/f'{seed}-F/900.pt')
        assert torch.equal(c,old['codes']) and first==old['i']
        for l,(u,v,t) in old['mem'].items():
            x,y,z=a['mem'][l];assert torch.equal(x,u) and torch.equal(y,v) and z==t
    if deep:
        data=dataset(ids,'cpu')
        obj=Current(seed,ids,'cpu',a) if current else Historical(seed,ids,'cpu',a)
    last=-1;counts=Counter();stage=0;version=0
    with (p/'steps.jsonl').open() as lines:
        for j in range(info['n']):
            r=json.loads(next(lines));i=r['i'];l=r['l']
            assert i==j+first and last<=r['begin']<=info['limit']
            last=r['begin'];base=local(c,l)
            if current:
                assert stream.layer(i)==l and r['ids']==h(np.concatenate(samples(stream,i)))
                w=base.view(ref.SHAPES[l]).numpy()
                edit=mode(meta,l,int((w==0).sum()))
                edges=pool(w,l,edit,rng(seed,2,i))[1]
                assert r['edit']==edit and h(np.array(edges,dtype=np.int16))==r['pool'] and [list(edges[jj]) for jj in r['pick']]==r['top']
                policy='RB' if i>=21120 else 'R0'
                vals={int(k):v for k,v in r['values'].items()}
                q=min(r['pick'],key=lambda k:(vals[k]['ce'],k) if policy=='RB' else (*[-x for x in vals[k]['dg']],k),default=None)
                ok=q is not None and (vals[q]['dg']>[0,0] if arm=='S' else vals[q]['a_ce']<vals[q]['parent'])
                assert r['policy']==policy and q==r['leader'] and ok==r['accept']
                if ok:
                    _,v,u,t=edges[q]
                    assert list(edges[q])==r['change'] and w[v,u]==r['old']
                    w[v,u]=t;version+=1
                update(meta,l,ok)
                if deep:actual=obj.step(data,arm)
            else:
                assert l==i%16
                if arm=='F':
                    k=r['stage']
                    assert k in (stage,stage+1) and (info['mini'] or k==phase(last))
                    if stage!=k:
                        counts.clear();stage=k
                        if deep:obj.reset(k)
                    counts[l]+=1
                    assert r['moments']==counts[l] and r['b']==(8 if info['mini'] else [128,512,8192][k])
                    batches=triple(ids,r['b'],gen)
                    if deep:actual=obj.step(data,info['mini'])
                else:
                    token=[194,2,seed,j]
                    batches=triple(ids,256,np.random.default_rng(token))
                    assert r['kind']==spec(info['factor'],info['side'])
                    if deep:
                        actual=mechanism(obj,data,l,token,info['factor'],info['side'],apply=True)
                        actual['i']=obj.i;obj.i+=1
                assert r['ids']==h(np.concatenate(batches))
                q=int(np.argmin(r['losses']));assert q==r['q']
                kind=r.get('kind','guard')
                assert len(set(r['ix']))==len(r['targets'])==32
                child=base.clone()
                indexes=range(q-1,q) if kind=='singles' and q else range(KS[q])
                for u in indexes:
                    pos=r['ix'][u];t=r['targets'][u]
                    assert 0<=pos<len(base) and -1<=t<=1 and (kind=='direct' or abs(t-int(base[pos]))<=1)
                    child[pos]=t
                assert r['changes']==delta(base,child)
                ev=r['ev']
                ok=bool(r['changes'][0]) and (kind=='none' or (ev>[0,0] if kind=='class' else ev[1]<ev[0]))
                assert ok==r['accept']
                if ok:base.copy_(child)
            if deep:
                for key in set(r)-{'cost','seconds','begin'}:assert json.loads(json.dumps(actual[key]))==r[key],(i,key)
            for path in clocks.pop(i+1,[]):
                b=load(path)
                assert torch.equal(b['codes'],c) and b['code_hash']==tracehash(c) and torch.equal(sc,b['scale'])
                if current:assert b['meta']==meta and b['version']==version
                if arm=='F':assert b['rng']==gen.bit_generator.state and (not path.stem.endswith('post') or not b['mem'])
        assert len(list(lines))<=1 and not set(clocks)-{first}
    assert info['mini'] or .99*info['limit']<=info['end']<=info['limit']
def complete(root):
    s=read(root/'terminal/status.json')
    assert s['status']=='COMPLETE_PENDING_REPLAY'
    for path,line in s['archives'].items():
        assert (root/path).read_text()==line and sha(root/path[:-7])==line.split()[0]
    assert read(root/'preflight/gate.json')['gate']=='PASS'
    assert read(root/'preflight/ids.json')=={k:v.tolist() for k,v in split().items()}
    evidence=read(root/'audit/data.json')
    assert len(evidence)==360
    for r in evidence:
        for a in r['arms']:
            gains=[a['ce'][0]-v for v in a['ce']]
            gain=gains[a['q']] if a['accept'] else 0
            assert gain==a['accepted'] and a['gain_s']==gain/a['seconds'] and max(gains)==a['oracle']
    choice=select(evidence)
    result=read(root/'terminal/results.json')
    assert choice==read(root/'audit/selection.json')==result['diagnostic']
    sets=split()
    for seed in SEEDS:
        for arm in ('FSCP' + ('LR' if choice['winner'] else '')):
            p=root/f'{seed}-{arm}'
            verify(p)
            if arm in 'LR':assert read(p/'info.json')['factor']==choice['winner']
    if choice['winner']:
        qa=get(dataset(sets['Qbranch'],'cpu'),sets['Qbranch'])
        gains=[]
        for seed,pair in zip(SEEDS,result['branch']['pairs'],strict=True):
            for a,x in zip('LR',pair,strict=True):
                compare(metric(load(root/f'{seed}-{a}/600.pt'),qa,'cpu'),x)
            gains.append(pair[0]['ce']-pair[1]['ce'])
        assert gains==result['branch']['gains'] and (result['branch']['status']=='SUPPORT')==(sum(v>0 for v in gains)>=2 and np.mean(gains)>0)
    else:assert result['branch']['status']=='STOP'
    for name,data in evaluate(root,sets,'cpu').items():
        recorded=result['main'][name]
        for r in data['curve']:
            q=next(q for q in recorded['curve'] if q['label']==r['label'])
            for k in ('Vsel','D2'):compare(r[k],q[k])
        assert recorded['final']['label']==data['final']['label']
        assert recorded['secondary']==min((q for q in recorded['curve'] if q['label'].isdigit()),key=lambda q:q['Vsel']['ce'])
def compare(x,y):
    assert x['n']==y['n'] and x['acc']==y['acc'] and abs(x['ce']-y['ce'])<2e-5
if __name__=='__main__':
    complete(Path(sys.argv[1]))
    print('PASS replay')
