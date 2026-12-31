"""GPU phases. All times except rental accounting use a monotonic clock."""
from core import *
import signal,subprocess,statistics,shutil
from collections import deque
from fixtures import fixtures
STOP=False
def request(*_):
    global STOP
    STOP=True
def guard(out,seconds=0):
    if STOP or (out/'STOP').exists() or time.time()+seconds>=deadline:
        raise RuntimeError('HOLD: interrupt or save reserve')
    if torch.cuda.is_available():
        m=torch.cuda.memory_stats()
        assert m['num_alloc_retries']==m['num_ooms']==0
def identity():
    return {f.name:sha(f) for f in list(ROOT.glob('*.py'))+[ROOT/'ordered.cu',ROOT/'kernels.so',ROOT/'build.sh']+[ROOT/'PROTOCOL.md',ROOT/'proof/cpu.json',SRC/'experiment_v59.py',SRC/'v7/model.py',SRC/'activation_quantization.py',SRC/'residual_followup_models.py']}
def safety(out):
    global deadline
    v=read(out/'rental.json')
    start,rate,fixed=[float(v[k]) for k in ('start_unix','all_in_usd_per_hour','fixed_usd')]
    assert 0<start<=time.time() and rate>0 and 0<=fixed<10
    deadline=min(1798704000,start+min(28800,3600*(10-fixed)/rate)-900)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    name=torch.cuda.get_device_name()
    assert name in ['NVIDIA GeForce RTX 5060','NVIDIA GeForce RTX 5060 Ti']
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    assert tuple(map(int,driver.split('.')))>=(580,65,6) and int(torch.version.cuda.split('.')[0])>=13
    assert shutil.disk_usage(out).total>=150000000000 and shutil.disk_usage(out).free>=5*10**9
    assert torch.backends.cuda.matmul.fp32_precision=='ieee' and torch.backends.cudnn.conv.fp32_precision=='ieee'
    info=dict(files=identity(),rental=v,name=name,driver=driver,torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__)
    path=out/'machine.json'
    if path.exists():assert read(path)==info
    else:dump(path,info)
    guard(out)
    signal.signal(signal.SIGTERM,request);signal.signal(signal.SIGINT,request)
    signal.signal(signal.SIGALRM,lambda *_:sys.exit('HOLD rental cap'))
    signal.alarm(max(1,int(deadline-time.time()+60)))
def tensors(d,sets,which):
    im,labels=d
    # Unavailable samples have no materialized input values in these arrays.
    x=torch.zeros((60000,90),device='cuda');y=torch.full((60000,),-1,dtype=torch.long,device='cuda')
    for name in which:
        ids=sets[name]
        xx,yy=prepare(im,labels,ids,'cuda')
        index=torch.tensor(ids,device='cuda')
        x.index_copy_(0,index,xx);y.index_copy_(0,index,yy)
    return x,y
def get(xy,ids):
    t=torch.as_tensor(ids,device=xy[0].device)
    return tuple(a.index_select(0,t) for a in xy)
def evaluate(net,xy,ids):
    x,y=get(xy,ids)
    a=torch.cat([net.forward(z) for z in x.split(256)])
    ce=float(F.cross_entropy(a,y))
    assert math.isfinite(ce)
    return dict(ce=ce,correct=int((a.argmax(1)==y).sum()),n=len(y),margin=float(margin(a,y).mean()))
def extra(net,row,xy,batch,train,seed,i):
    ids=rng(seed,3,i).choice(np.setdiff1d(train,batch),256,replace=False)
    assert not np.intersect1d(ids,batch).size
    x,y=get(xy,ids)
    new=net.forward(x)
    with temporary(net,[(*row['change'][:3],row['old'])]):old=net.forward(x)
    a=old.argmax(1)==y;b=new.argmax(1)==y
    return dict(ids=hashbuf(ids.tobytes()),rescue=int((~a&b).sum()),harm=int((a&~b).sum()),
        ce=float(F.cross_entropy(old,y)-F.cross_entropy(new,y)),margin=float((margin(new,y)-margin(old,y)).mean()))
class Run:
    def __init__(self,seed,k,train,device='cuda',N=None,checkpoint=None):
        self.seed=seed;self.k=k;self.N=N;self.train=train
        self.stream=Stream(train,seed);self.buf=Buffers(device)
        self.net=state(seed,device)
        self.i=self.age=0;self.last=[[] for _ in range(16)];self.edit=[False]*16
        self.diag=-1
        if checkpoint:
            assert (seed,k,N)==(checkpoint['seed'],checkpoint['k'],checkpoint['N'])
            self.net=state(seed,device,checkpoint['codes'])
            self.net.version=checkpoint['version']
            for f in ['last','i','age','edit','diag']:setattr(self,f,checkpoint[f])
            assert self.net.digest()==checkpoint['digest']
    def pack(self):
        return dict(codes=flat(self.net).cpu(),scales=self.net.scales.cpu(),digest=self.net.digest(),version=self.net.version,
          **{f:getattr(self,f) for f in ['last','i','age','edit','diag','seed','k','N']})
    def step(self,xy):
        i=self.i;l=self.stream.layer(i);ids=self.stream.batch(i)
        x,y=get(xy,ids)
        zero=int((self.net.codes[l]==0).sum())
        if self.N and i>=30*self.N:self.edit=[True]*16
        self.edit[l]=unlock(zero,self.last[l],i,self.N,self.edit[l])
        row=trial(self.net,x,y,ids,l,self.edit[l],self.seed,i,self.k,self.buf)
        reject=row['change'] is None
        self.last[l]=(self.last[l]+[int(reject)])[-200:]
        if all(self.edit):self.age+=1
        if self.N and i>=30*self.N and self.diag!=i//self.N and not reject:
            row['holdout']=extra(self.net,row,xy,ids,self.train,self.seed,i)
            self.diag=i//self.N
        self.i+=1
        return row
def write(f,row):
    f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
def replay(seed,log,n,d):
    net=state(seed,d)
    with open(log) as f:
        for i in range(n):
            r=json.loads(next(f));assert r['i']==i
            if r['change'] is not None:commit(net,r['change'])
    return net
def smoke(xy,sets):
    for s in range(3):
        check=ref.STEModel(s,.5,'fixed')
        _,a,b=check.effective()
        assert all(torch.equal(u.cpu(),v) for u,v in zip((a,b),ref.initial(s)))
    model=ref.STEModel(0,.5,'fixed')
    lr=torch.tensor(.003,device='cuda')
    opt=torch.optim.Adam(model.parameters(),lr=lr,capturable=True)
    x,y=get(xy,sets['train'][:128]);original=[p.detach().clone() for p in model.parameters()]
    def step():
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x),y);loss.backward();opt.step()
        return loss
    st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):step()
    torch.cuda.current_stream().wait_stream(st);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):loss=step()
    with torch.no_grad():
        for p,a in zip(model.parameters(),original):p.copy_(a)
        for s in opt.state.values():
            for a in s.values():
                if torch.is_tensor(a):a.zero_()
        assert all(torch.equal(p,a) for p,a in zip(model.parameters(),original))
        assert all(not t.count_nonzero() for s in opt.state.values() for t in s.values() if torch.is_tensor(t))
        _,c,sc=model.effective()
        assert all(torch.equal(u.cpu(),v) for u,v in zip((c,sc),ref.initial(0)))
        assert torch.equal(model(x),state(0,'cuda').forward(x))
    graph.replay();torch.cuda.synchronize()
    assert torch.isfinite(loss) and any(not torch.equal(p,a) for p,a in zip(model.parameters(),original))
    return dict(loss=float(loss.detach()),reset=True,graph=True,initial=state(0).digest(),pid=os.getpid())
def ste(out,im,y,sets):
    ref.ROOT=out/'ste'
    def historical():
        return [prepare(im,y,sets[n],'cuda') for n in ['train','val']]+[None]
    ref.datasets=historical
    for s in range(3):
        guard(out,180)
        cfg=dict(seed=s,id=f'E188-fixed-s{s}',gain=.5,scale_mode='fixed',lr=.003,batch=128,epochs=100)
        model=ref.STEModel(s,.5,'fixed')
        _,c,sc=model.effective()
        assert all(torch.equal(u.cpu(),v) for u,v in zip((c,sc),ref.initial(s)))
        del model
        path=ref.ROOT/'runs'/cfg['id']
        if (path/'summary.json').exists():continue
        torch.cuda.reset_peak_memory_stats()
        ref.train_bp(cfg)
        dump(path/'memory.json',dict(peak=torch.cuda.max_memory_allocated()))
    dump(out/'ste.json',dict(done=True))
def pilot(out,xy,sets):
    root=out/'pilot';root.mkdir()
    before=clock();runs={};speeds={4:[],8:[]};late={4:[],8:[]}
    for j,s in enumerate(SEEDS):
        for k in ([4,8] if not j else [8,4]):
            guard(out,190)
            warm=Run(s,k,sets['pilot'])
            for _ in range(16):warm.step(xy)
            warm.edit=[True]*16
            sync('cuda');a=clock()
            for _ in range(32):warm.step(xy)
            sync('cuda');late[k].append(32/(clock()-a))
            del warm
            run=Run(s,k,sets['pilot']);tag=f'{s}-{k}'
            torch.cuda.reset_peak_memory_stats()
            log=root/(tag+'.jsonl')
            with log.open('x',buffering=1) as f:
                sync('cuda');start=clock()
                while True:
                    guard(out)
                    row=run.step(xy);sync('cuda')
                    row['elapsed']=clock()-start
                    row['within']=row['elapsed']<=180
                    write(f,row)
                    if not row['within']:break
            n=run.i-1
            assert n>0
            speeds[k].append(n/180)
            runs[tag]=dict(n=n,peak=torch.cuda.max_memory_allocated(),log_sha=sha(log))
    dump(root/'locked.json',runs)
    advantages=[];overhead=[]
    for s in SEEDS:
        m=min(runs[f'{s}-{k}']['n'] for k in (4,8))
        initial=evaluate(state(s,'cuda'),xy,sets['audit'])
        for k in (4,8):
            guard(out)
            tag=f'{s}-{k}';r=runs[tag];log=root/(tag+'.jsonl')
            assert sha(log)==r['log_sha']
            net=replay(s,log,r['n'],'cuda')
            t=clock()
            final=evaluate(net,xy,sets['audit'])
            save(root/(tag+'.pt'),flat(net).cpu());overhead.append(clock()-t)
            equal=evaluate(replay(s,log,m,'cuda'),xy,sets['audit'])
            rr=[json.loads(line) for line in log.read_text().splitlines()][:r['n']]
            r.update(initial=initial,final=final,gain=initial['ce']-final['ce'],equal=equal,equal_n=m,
               exact=sum(len(q['pick']) for q in rr),suffix=sum(q['suffix'] for q in rr),
               select_s=sum(q.get('select_s',0) for q in rr),measure_s=sum(q.get('measure_s',0) for q in rr))
        advantages.append(runs[f'{s}-8']['gain']-runs[f'{s}-4']['gain'])
    k,N=k_n(advantages,speeds)
    estimate=1.1*50*(N/min(speeds[k]+late[k])+max(overhead))
    span=time.time()-read(out/'g0-start.json')['start']
    result=dict(k=k,N=N,advantages=advantages,runs=runs,late=late,speeds=speeds,estimate=estimate,
        elapsed=clock()-before,span=span,ids=read(ROOT/'proof/cpu.json')['ids'],machine=sha(out/'machine.json'))
    dump(root/'report.json',result)
    assert span<=1800 and estimate<7200
    guard(out,3*estimate+600)
    dump(out/'K-N.json',result)
    print('K/N freeze',k,N,sha(out/'K-N.json'))
def checkfreeze(out,file,env):
    assert os.environ[env]==sha(out/file)
    return read(out/file)
def tdt(out,xy,sets,seed,kn):
    k,N=kn['k'],kn['N']
    path=out/f'tdt{seed}';path.mkdir(exist_ok=True)
    if (path/'final.json').exists():return
    latest=path/'latest.pt'
    backup=torch.load(latest,map_location='cpu',weights_only=True) if latest.exists() else None
    run=Run(seed,k,sets['train'],'cuda',N,backup)
    anchor=clock()
    prior=backup['elapsed'] if backup else 0.
    spent=lambda:prior+clock()-anchor
    curve=backup['curve'] if backup else []
    peak=backup['peak'] if backup else 0
    torch.cuda.reset_peak_memory_stats()
    def snapshot(name=None):
        nonlocal peak
        peak=max(peak,torch.cuda.max_memory_allocated())
        state0=dict(**run.pack(),curve=curve,peak=peak,elapsed=spent(),freeze=sha(out/'K-N.json'))
        if name:save(path/name,state0)
        save(latest,state0)
    def validate_epoch():
        metric=evaluate(run.net,xy,sets['val'])
        better=not curve or metric['ce']<curve[-1]['best']
        curve.append(dict(i=run.i,age=run.age,elapsed=spent(),**metric,best=metric['ce'] if better else curve[-1]['best']))
        snapshot('best.pt' if better else None)
        dump(path/'curve.json',curve)
        print(seed,curve[-1],flush=True)
    if backup:
        assert backup['freeze']==sha(out/'K-N.json')
    else:
        save(path/'initial.pt',run.pack())
        validate_epoch()
    log=path/'steps.jsonl'
    if backup and log.exists():
        with log.open('rb') as f:
            for i in range(run.i):assert json.loads(next(f))['i']==i
            if f.read(1):raise RuntimeError('HOLD uncheckpointed log tail')
    with log.open('a',buffering=1) as f:
        while True:
            code=status([a['best'] for a in curve],run.age,N,spent())
            if code!='RUN' or spent()>=7198:
                if code=='RUN':code='BUDGET'
                break
            try:guard(out,3)
            except RuntimeError:
                snapshot();raise
            row=run.step(xy);sync('cuda')
            row['elapsed']=spent();write(f,row)
            if run.i%N==0:validate_epoch()
    snapshot('last.pt')
    best=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
    selected=evaluate(state(seed,'cuda',best['codes']),xy,sets['val'])
    assert selected['ce']==curve[-1]['best']
    aggregate=[Counter() for _ in range(16)]
    with log.open() as f:
        for line in f:
            row=json.loads(line)
            q=aggregate[row['l']]
            q.update({'attempts':1,'reject':int(row['change'] is None),'measured':len(row['pick']),
                'suffix':row['suffix'],'measure_seconds':row.get('measure_s',0),'select_seconds':row.get('select_s',0),
                'physical':row['physical'],'receivers':len(set(row.get('receivers',[])))})
            q.update({'candidates_'+t:n for t,n in row['offered'].items()})
            if row['change']:q['accepted_'+row['transition']]+=1
    for l,q in enumerate(aggregate):
        q['zeros']=int((run.net.codes[l]==0).sum())
        q['density']=1-q['zeros']/run.net.codes[l].numel()
    dump(path/'layers.json',aggregate)
    dump(path/'final.json',dict(seed=seed,status=code,selected=selected,elapsed=spent(),steps=run.i,peak=peak,
        best_i=best['i'],last=evaluate(run.net,xy,sets['val']),log=sha(log)))
def freeze(out):
    pairs=[];files={}
    for s in range(3):
        a=out/f'tdt{s}';b=out/'ste/runs'/f'E188-fixed-s{s}'
        t=read(a/'final.json');bp=read(b/'summary.json')
        assert t['log']==sha(a/'steps.jsonl') and bp['status']=='complete'
        for f in (a/'best.pt',b/'best.pt',a/'final.json',b/'summary.json',a/'steps.jsonl',a/'layers.json',a/'curve.json',b/'metrics.csv',a/'last.pt',b/'last.pt'):
            files[str(f.relative_to(out))]=sha(f)
        scores=[t['selected']['correct'],round(bp['best_validation']['accuracy']*5000)]
        curve=read(a/'curve.json')
        at=[r for r in curve if r['elapsed']<=bp['seconds']]
        target=next((r['elapsed'] for r in curve if r['correct']>=scores[1]),None)
        pairs.append(dict(seed=s,tdt=t,ste=bp,ste_peak=read(b/'memory.json')['peak'],diff=scores[0]-scores[1],
            same_time=at[-1] if at else None,target_first_observed=target))
    d=[p['diff'] for p in pairs]
    verdict='HOLD' if not all(p['tdt']['status']=='CONVERGED' for p in pairs) else ('GO' if sum(d)>0 and sum(a>0 for a in d)>=2 else 'STOP')
    dump(out/'results.json',dict(pairs=pairs,decision=verdict,mean_pp=statistics.mean(d)/50,se_pp=statistics.stdev(d)/math.sqrt(3)/50,files=files))
    print(verdict,sha(out/'results.json'))
def test_once(out):
    results=checkfreeze(out,'results.json','E188_RESULTS_SHA')
    for f,h in results['files'].items():assert sha(out/f)==h
    assert results['decision']!='HOLD'
    (out/'test.started').touch(exist_ok=False)
    from torchvision.datasets import MNIST
    ds=MNIST(SRC/'data',train=False,download=False)
    x,y=prepare(ds.data.numpy(),ds.targets.numpy(),np.arange(10000),'cuda')
    scores={}
    for f in results['files']:
        if f.endswith('/best.pt'):
            chk=torch.load(out/f,map_location='cpu',weights_only=True)
            scores[f]=ref.evaluate(chk['codes'],chk['scales'],(x,y),.5)
            dump(out/'official.json',scores)
def dispatch(mode,out):
    proof=read(ROOT/'proof/cpu.json')
    assert proof['pass']
    safety(out)
    im,y,sets=data()
    assert np.array_equal(np.load(ROOT/'proof/pilot_ids.npy'),np.concatenate([sets['audit'],sets['pilot']]))
    assert proof['ids']=={n:hashbuf(v.tobytes()) for n,v in sets.items()}
    if mode=='smoke':
        assert not (out/'g0-start.json').exists()
        dump(out/'g0-start.json',dict(start=time.time()))
        dump(out/'smoke.json',smoke(tensors((im,y),sets,['pilot']),dict(train=sets['pilot'])));return
    assert read(out/'smoke.json')['graph']
    if mode=='gpu':
        fixtures('cuda',out);return
    assert read(out/'cuda.json')['pass']
    if mode=='pilot':
        independent=read(out/'independent.json')
        assert independent['passed'] and independent['machine']==sha(out/'machine.json')
        assert time.time()-read(out/'g0-start.json')['start']<1800-720
        guard(out,800)
        pilot(out,tensors((im,y),sets,['pilot','audit']),sets);return
    kn=checkfreeze(out,'K-N.json','E188_KN_SHA')
    assert kn['machine']==sha(out/'machine.json')
    if mode=='ste':ste(out,im,y,sets);return
    assert read(out/'ste.json')['done']
    if mode=='train':
        xy=tensors((im,y),sets,['train','val'])
        for seed in range(3):
            guard(out,10)
            tdt(out,xy,sets,seed,kn)
    elif mode=='freeze':freeze(out)
    elif mode=='test':test_once(out)
