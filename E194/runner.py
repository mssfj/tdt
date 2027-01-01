from mechanism import *
import os,tarfile,subprocess,shutil,platform
def pulse(root):
    (root/'pulse').touch()
    if (root/'live').exists():
        assert time.time()-(root/'watch').stat().st_mtime<45 and time.time()<read(root/'live')['start']+45900
def pack(root,p):
    dst=root/(p.name+'.tar.gz')
    tmp=dst.with_suffix('.partial')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:t.add(p,arcname=p.name)
    tmp.replace(dst)
    digest=sha(dst)
    with tarfile.open(dst) as t:
        for f in t:
            if f.isfile():assert hashbuf(t.extractfile(f).read())==sha(root/f.name)
    Path(str(dst)+'.sha256').write_text(digest+'  '+dst.name+'\n')
def checkpoint(p,label,a,seconds):
    a=cpu(a)
    a.update(seconds=seconds,bytes=tensors_size(a),version194=1,code_hash=tracehash(a['codes']))
    save(p/(str(label)+'.pt'),a)
def peak(d):
    return dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()) if d=='cuda' else {}
def trajectory(root,seed,arm,data,ids,d,parent=None,factor=None,side=None,mini=False):
    p=root/f'{seed}-{arm}';p.mkdir()
    if d=='cuda':torch.cuda.reset_peak_memory_stats()
    branch=side is not None
    m=Historical(seed,ids,d,parent) if branch or arm=='F' else Current(seed,ids,d)
    checkpoint(p,0,m.snapshot(),0)
    limit=600 if branch else 3600
    marks=[k for k in [1,5,10,30,60,120,300,600,900,1200,1800,2400,3000] if k<limit]
    n=0;end=0;last=0;prev=None
    with (p/'steps.jsonl').open('x') as file:
        start=timed(d)
        while True:
            now=timed(d)-start
            if mini and n>=(3 if arm=='F' else 2) or not mini and now>=limit:break
            if not mini and arm=='F' and phase(now)>m.stage:
                k=[30,900][m.stage];marks.remove(k);checkpoint(p,k,m.snapshot(),now);m.reset(phase(now));checkpoint(p,str(k)+'post',m.snapshot(),timed(d)-start)
            if not mini and now>=limit-5:prev=m.snapshot()
            if now-last>5 or n==0:pulse(root);last=now
            if branch:
                a=mechanism(m,data,m.i%16,[194,2,seed,n],factor,side,apply=True)
                a.update(i=m.i);m.i+=1
            elif arm=='F':a=m.step(data,mini)
            else:a=m.step(data,arm)
            a.update(begin=now)
            file.write(json.dumps(a,allow_nan=False,separators=(',',':'))+'\n');file.flush()
            t=timed(d)-start
            if not mini and t>limit:
                assert prev is not None
                break
            prev=None;n+=1;end=t
            if mini and arm=='F' and n<3:marks=[30 if n==1 else 900]
            while marks and (not mini and t>=marks[0] or mini and arm=='F' and n<=2):
                k=marks.pop(0)
                checkpoint(p,k,m.snapshot(),t)
                if arm=='F' and k in (30,900):
                    m.reset(phase(k));checkpoint(p,str(k)+'post',m.snapshot(),timed(d)-start)
                if mini:break
    assert n and (mini or .99*limit<=end<=limit)
    checkpoint(p,limit,prev if prev is not None else m.snapshot(),end)
    dump(p/'info.json',dict(seed=seed,arm=arm,side=side,factor=factor,n=n,limit=limit,end=end,wall=timed(d)-start,mini=mini,peak=peak(d)))
    pack(root,p)
def bp(root,seed,data,ids,d,trial=False):
    p=root/f'{seed}-P';p.mkdir()
    ref.setup(seed)
    torch.cuda.reset_peak_memory_stats()
    begin=timed(d)
    model=ref.STEModel(seed,.5,'fixed')
    lr=torch.tensor(.003,device=d)
    opt=torch.optim.Adam(model.parameters(),lr=lr,capturable=True)
    x,y=get(data,ids[:128])
    original=[a.detach().clone() for a in model.parameters()]
    def one():
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x),y);loss.backward();opt.step()
        return loss
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):one()
    torch.cuda.current_stream().wait_stream(stream);sync(d)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):loss=one()
    with torch.no_grad():
        for a,v in zip(model.parameters(),original):a.copy_(v)
        for st in opt.state.values():
            for v in st.values():
                if torch.is_tensor(v):v.zero_()
    gen=np.random.default_rng(seed+100000)
    rates=read('lr.json')[0 if trial else SEEDS.index(seed)]
    if trial:rates=rates[:1]
    _,c,s=model.effective()
    assert all(torch.equal(u.cpu(),v) for u,v in zip((c,s),ref.initial(seed)))
    checkpoint(p,0,dict(codes=c,scale=s,i=0),0)
    start=timed(d);i=0
    for j,r in enumerate(rates,1):
        lr.fill_(r);order=gen.permutation(ids)
        for k in range(0,len(ids)-127,128):
            xx,yy=get(data,order[k:k+128]);x.copy_(xx);y.copy_(yy);graph.replay();i+=1
        _,c,s=model.effective()
        assert torch.isfinite(loss) and sign(c)
        checkpoint(p,j,dict(codes=c,scale=s,i=i,lr=r,order=h(order)),timed(d)-start)
        pulse(root)
    save(p/'optimizer.bin',cpu(dict(params=model.state_dict(),opt=opt.state_dict())))
    info=dict(seed=seed,arm='P',prep=start-begin,elapsed=timed(d)-start,peak=peak(d),epochs=len(rates),state_bytes=tensors_size([model.state_dict(),opt.state_dict()]))
    dump(p/'info.json',info);pack(root,p)
    return info
def metric(a,xy,d):
    x,y=xy
    mats=ref.matrices(a['codes'].to(d),a['scale'].to(d))
    z=torch.cat([ref.forward(t,mats,.5) for t in x.split(256)])
    return dict(ce=objective(z,y),acc=float((z.argmax(1)==y).double().mean()),n=len(y))
def evaluate(root,sets,d):
    data={k:get(dataset(sets[k],d),sets[k]) for k in ('D2','Vsel')}
    result={}
    for seed in SEEDS:
        for arm in 'FSCP':
            p=root/f'{seed}-{arm}'
            rows=[]
            for path in sorted(p.glob('*.pt'),key=lambda a:int(a.stem.replace('post',''))):
                a=load(path)
                rows.append(dict(label=path.stem,seconds=a['seconds'],updates=a.get('i',a.get('meta',{}).get('i')),**{k:metric(a,v,d) for k,v in data.items()}))
            main=[r for r in rows if r['label'].isdigit()]
            result[p.name]=dict(curve=rows,final=main[-1],secondary=min(main,key=lambda r:r['Vsel']['ce']),
               first_D2_CE_le_05=next((r['seconds'] for r in main if r['D2']['ce']<=.5),None))
            if d=='cuda':pulse(root)
    return result
