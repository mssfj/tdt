"""Local smoke or on-host Codex research entry point. No service API calls."""
from engine import *
from backup import publish
from guard import Guard,machine,need
import argparse,signal,platform,shutil
def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def put(path,obj):
    text=json.dumps(obj,separators=(',',':'),allow_nan=False)
    path.write(text+'\n')
def verify_states(a,b):
    assert a.net.digest()==b.net.digest() and a.net.version==b.net.version
    assert a.meta==b.meta and torch.equal(a.net.scales.cpu(),b.net.scales.cpu())
def gates(ids,host,device,states,out,guard,reps):
    cpu_data=host if device=='cpu' else dataset(ids,'cpu')
    totals=[0.,0.]
    report=[]
    same=True
    for name,snap in states.items():
        guard.check()
        a=PathState(CAL,ids,device,snap)
        b=PathState(CAL,ids,device,snap)
        c=PathState(CAL,ids,'cpu',snap)
        d=PathState(CAL,ids,'cpu',snap)
        for _ in range(16):
            guard.check()
            r=a.step(host,'R0',False)
            x,debug=oracle(b,host)
            compare(r,x,debug,a,b)
            v=c.step(cpu_data,'R0',False)
            y,dbg=oracle(d,cpu_data)
            compare(v,y,dbg,c,d)
            assert all(r[k]==v[k] for k in r if k not in ('cost','scorehash','scores','values'))
            if r['pick']:
                for key in ['base','suffix','measured']:fixtures.equality(debug[key],dbg[key])
                assert np.array_equal(debug['ix'],dbg['ix']) and x['count']==y['count']
                assert sorted(r['pick'],key=lambda q:(*r['values'][q]['dg'],-q))==sorted(v['pick'],key=lambda q:(*v['values'][q]['dg'],-q))
            verify_states(a,c)
        a,b=[PathState(CAL,ids,device,snap) for _ in range(2)]
        t0=a.cost
        matches=0
        for j in range(reps):
            guard.check()
            if j%2:
                y=b.step(host,'RB',True);x=a.step(host,'RB',False)
            else:
                x=a.step(host,'RB',False);y=b.step(host,'RB',True)
            ok=all(x[k]==y[k] for k in x if k not in ('cost','values','full'))
            ok=ok and all(y['values'][q]['ce']==x['values'][q]['ce'] for q in x['pick'])
            if ok and x['pick']:ok=x['values'][x['leader']]==y['values'][y['leader']]
            ok=ok and a.meta==b.meta and a.net.digest()==b.net.digest() and a.net.version==b.net.version
            matches+=int(ok)
            same=same and ok
        totals[0]+=a.cost-t0;totals[1]+=b.cost-t0
        report.append(dict(stage=name,rb=matches,trials=reps,strict=a.cost-t0,lazy=b.cost-t0,r0=16))
    lazy=same and totals[1]<totals[0]
    dump(out/'gates.json',dict(stages=report,totals=totals,lazy=lazy))
    return lazy
class Local:
    def check(self,extra=0):pass
def snapfile(d,label):return d/(str(label)+'.pt')
def cycle(branch,data,policy,lazy,guard,limit=None):
    records=[]
    for _ in range(16):
        guard.check()
        row=branch.step(data,policy,lazy)
        if limit is not None and branch.cost>limit:return None
        records.append(row)
    assert sorted(r['l'] for r in records)==list(range(16))
    return records
def calibrate(ids,data,device,out,guard,smoke):
    t=clock()
    x,_=get(data,ids[:256])
    fixtures.basics()
    if not smoke:
        for d in ['cpu','cuda']:
            guard.check()
            v=fixtures.all6(x.to(d),d,out,CAL)
            dump(out/f'fixture-{d}.json',v)
    for policy in ['R0','RA','RB']:
        warm=PathState(CAL,ids,device)
        for _ in range(2 if smoke else 8):
            guard.check()
            warm.step(data,policy,False)
    warm_seconds=clock()-t
    b=PathState(CAL,ids,device)
    start=clock()
    target=48 if smoke else 120*N
    points=[0,16,32] if smoke else [0,15*N,60*N]
    states={0:b.snapshot()}
    with (out/'calibration.jsonl').open('x') as f:
        while b.i<target:
            rows=cycle(b,data,'R0',False,guard)
            put(f,dict(i=b.i,cost=b.cost,digest=b.net.digest(),rows=rows))
            if b.i==(16 if smoke else SWITCH):
                save(out/'cal-switch.pt',b.snapshot())
            if b.i in points:states[b.i]=b.snapshot()
            if b.i%N==0:
                f.flush()
                if not smoke:(out/'progress.live').touch()
                save(out/'cal-latest.pt',b.snapshot())
                print('calibration',b.i,b.cost,flush=True)
                if not smoke and b.i==16*N:
                    forecast=guard.early(clock()-start)
                    dump(out/'early.json',forecast)
                    print('blind forecast',forecast,flush=True)

                guard.check((clock()-start)*(target-b.i)/b.i+300)
    elapsed=clock()-start
    C=b.cost
    for n,a in states.items():save(out/f'cal-{n}.pt',a)
    save(out/'cal-end.pt',b.snapshot())
    snap=load(out/'cal-switch.pt')
    left,right=[PathState(CAL,ids,device,snap) for _ in range(2)]
    for _ in range(16):
        guard.check()
        a=left.step(data,'RB' if smoke else 'S',False)
        b2=right.step(data,'RB',False)
        assert all(a[k]==b2[k] for k in a if k!='cost')
        verify_states(left,right)
    lazy=gates(ids,data,device,states,out,guard,4 if smoke else 256)
    if not lazy:
        # Untimed restart at stage checkpoints followed by timed full RB calibration.
        costs=[]
        for a in states.values():
            p=PathState(CAL,ids,device,a)
            for _ in range(4 if smoke else 64):
                guard.check();p.step(data,'RB',False)
            costs.append(p.cost-a['cost'])
        dump(out/'full-rb-recalibration.json',costs)
    dump(out/'calibration.json',dict(C=C,steps=b.i,wall=elapsed,overhead=elapsed-C,
        warm=warm_seconds,full=b.full,suffix=b.suffix,lazy=lazy,total=clock()-t))
    return C,elapsed,lazy
def save_prefix(src,dst,n,main):
    for label in FRACTIONS:
        path=snapfile(src,'f'+str(label))
        if path.exists() and load(path)['meta']['i']<=n:
            shutil.copyfile(path,dst/path.name)
    for file in src.glob('n*.pt'):
        if int(file.stem[1:])<=n:shutil.copyfile(file,dst/file.name)
    shutil.copyfile(src/'switch.pt',dst/'switch.pt')
    dump(dst/'prefix.json',dict(source=src.name,steps=n,cost=main['cost'],digest=main['digest'],hash=sha(src/'switch.pt')))
def trajectory(ids,data,device,s,p,C,lazy,out,guard,smoke):
    wall=clock()
    d=out/f'{s}-{p}'
    d.mkdir()
    prefix=16 if smoke else SWITCH
    unit=16 if smoke else N
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    snap=None
    if p=='S':
        src=out/f'{s}-R0'
        snap=load(src/'switch.pt')
        assert snap['meta']['i']==prefix
        save_prefix(src,d,prefix,snap)
    b=PathState(s,ids,device,snap)
    last=b.snapshot()
    if snap:
        assert last['cost']==snap['cost'] and last['digest']==snap['digest'] and last['meta']==snap['meta']
    start_cost=b.cost
    thresholds={k:C*k/100 for k in FRACTIONS}
    if smoke:thresholds={k:16*max(1,k*4//100) for k in FRACTIONS}
    pending={k for k in thresholds if not snapfile(d,'f'+str(k)).exists()}
    ignored=0.
    intervals=[]
    count=0
    with (d/'cycles.jsonl').open('x') as f:
        while True:
            if smoke and b.i==64:break
            if not smoke and b.cost>=C:break
            prev=b.cost
            rows=cycle(b,data,'RB' if smoke and p=='S' else p,lazy,guard,None if smoke else C)
            if rows is None:
                ignored=b.cost-prev
                b.restore(last)
                break
            count+=1
            current=b.snapshot()
            for k in sorted(pending.copy()):
                if (b.i if smoke else b.cost)>thresholds[k]:
                    save(snapfile(d,'f'+str(k)),last)
                    pending.remove(k)
            put(f,dict(step=b.i,cost=b.cost,version=b.net.version,digest=current['digest'],
                history=statehash(b.meta),density=float((current['codes']!=0).double().mean()),rows=rows))
            if b.i%unit==0:
                f.flush()
                save(snapfile(d,'n'+str(b.i)),current)
                if not smoke:(out/'progress.live').touch()
                print('N',s,p,b.i//unit,round(b.cost,3),flush=True)
            if b.i==prefix:save(d/'switch.pt',current)
            if count%44==0:save(d/'latest.pt',current)
            last=current
    for k in pending:save(snapfile(d,'f'+str(k)),last)
    assert b.i%16==0 and b.cost==last['cost']
    ratio=b.cost/C
    if not smoke:need(.95<=ratio<=1 and b.i>=SWITCH,'cycle or 30N unavailable')
    result=dict(seed=s,branch=p,steps=b.i,N=b.i/N,cost=b.cost,ratio=ratio,shared=start_cost,
                paid_execution=b.cost-start_cost,discarded_probe=ignored,wall=clock()-wall,full=b.full,
                suffix=b.suffix,suffix64=16*b.suffix,examples=256*b.full+1024*b.suffix,digest=last['digest'],
                peak=torch.cuda.max_memory_allocated() if device=='cuda' else 0,log_hash=sha(d/'cycles.jsonl'))
    result['other_wall']=result['wall']-result['paid_execution']-ignored
    dump(d/'end.json',result)
    return result

def audit(d,r,smoke):
    n=16 if smoke else SWITCH
    files=[(d,r['steps'])]
    if r['branch']=='S':
        src=d.parent/f"{r['seed']}-R0"
        assert sha(d/'switch.pt')==sha(src/'switch.pt')
        assert load(src/'switch.pt')['cost']==r['shared']
        files.insert(0,(src,n))
    changes={}
    i=accepted=flips=undo=physical=full=suffix=0
    cost=0
    for folder,stop in files:
        with (folder/'cycles.jsonl').open() as f:
            for line in f:
                block=json.loads(line)
                for row in block['rows']:
                    assert row['i']==i and row['cost']>cost
                    cost=row['cost']
                    i+=1
                    full+=row['full'];suffix+=row['suffix'];physical+=row['physical']
                    if row['accept']:
                        *key,t=row['change']
                        accepted+=1
                        flips+=int(t*row['old']==-1)
                        undo+=int(changes.get(tuple(key))==t)
                        changes[tuple(key)]=row['old']
                assert i==block['step'] and cost==block['cost']
                if i==stop:break
        assert i==stop
    assert (cost,full,suffix,block['digest'])==(r['cost'],r['full'],r['suffix'],r['digest'])
    cp=load(d/'f100.pt')
    assert cp['cost']==cost and cp['digest']==block['digest'] and statehash(cp['meta'])==block['history']
    return dict(accept=accepted,rate=accepted/i,flips=flips,reverse=undo,density=block['density'],physical=physical)
def decide(pairs):
    go={};stats={}
    for k,v in pairs.items():
        assert len(v)==6 and np.isfinite(v).all()
        a,b=np.array(v).T
        strict=k.endswith('-R0')
        go[k]=bool(a.mean()>=(.5 if strict else .2) and (a>0).sum()>=5 and (b.mean()<0 if strict else b.mean()<=0))
        stats[k]=dict(pp=float(a.mean()),ce=float(b.mean()),positive=int((a>0).sum()),ranges=np.array([np.min(v,0),np.max(v,0)]).tolist(),passes=go[k])
    pick='RA' if go['RA-R0'] else None
    if go['RB-R0'] and (not pick or go['RB-RA']):pick='RB'
    if go['S-R0'] and (not pick or go['S-'+pick]):pick='S'
    return dict(selection=pick or 'NO GO',stats=stats)
def evaluate(out,results,ids,hold,device,common,guard,smoke):
    start=clock()
    data=dataset(hold,device)
    train=dataset(ids,device)
    x,y=get(data,hold[:4096])
    u,v=get(data,hold[4096:])
    curves={}
    for r in results:
        s,p=r['seed'],r['branch']
        key=f'{s}-{p}'
        d=out/key
        curves[key]={}
        logits={}
        for f in ['switch','n'+str(common)]+['f'+str(k) for k in FRACTIONS]:
            guard.check()
            b=PathState(s,ids,device,load(d/(f+'.pt')))
            z=torch.cat([b.net.forward(t) for t in x.split(256)])
            assert torch.isfinite(z).all()
            curves[key][f]=dict(i=b.i,cost=b.cost,acc=float((z.argmax(1)==y).double().mean()*100),ce=objective(z,y))
            logits[f]=z.cpu().numpy()
        base=b.net.forward(u)
        logits['Q']=base.cpu().numpy()
        copy_b=PathState(s,ids,device,b.snapshot())
        row=copy_b.step(train,'RB' if smoke and p=='S' else p,False)
        q=[]
        for j,e in enumerate(row['top']):
            z=measure(b.net,u,e)
            logits['Q'+str(j)]=z.cpu().numpy()
            q.append(dict(dg=dg(z,base,v),ce_delta=objective(z,v)-objective(base,v)))
        dump(d/'Q.json',dict(hypothetical=row,base_ce=objective(base,v),top=q))
        np.savez_compressed(d/'audit.npz',**logits)
    def compare_at(f):
        pairs={}
        for a,b in [('RA','R0'),('RB','R0'),('S','R0'),('RB','RA'),('S','RA'),('S','RB')]:
            pairs[a+'-'+b]=[[curves[f'{s}-{a}'][f][m]-curves[f'{s}-{b}'][f][m] for m in ['acc','ce']] for s in seeds]
        return pairs
    seeds=sorted(set(r['seed'] for r in results))
    pairs=compare_at('f100')
    late={p:float(np.mean([curves[f'{s}-{p}']['f100']['acc']-curves[f'{s}-{p}']['f75']['acc'] for s in seeds])) for p in POLICIES}
    guard.check()
    dump(out/'report.json',dict(curves=curves,primary='RA-R0',multiple_comparisons=True,seeds=seeds,
        paired_pp_ce=pairs,common=common,equal_trials=compare_at('n'+str(common)),late_pp=late,
        unresolved=[p for p in late if late[p]>=.2],decision='SMOKE_ONLY' if smoke else decide(pairs),diagnostic_seconds=clock()-start))
def main(out,smoke):
    t=clock()
    guard=Local() if smoke else Guard(out)
    device='cpu' if smoke else 'cuda'
    ids,hold=plan(out)
    seeds=[193199] if smoke else SEEDS
    work=[(s,p) for s in seeds for p in (POLICIES if smoke else order(s))]
    dump(out/'environment.json',dict(smoke=smoke,work=work,hardware=dict(torch=str(torch.__version__)) if smoke else machine(out),
        python=platform.python_version(),sources={str(p):sha(p) for g in ['*.py','src/*.py','src/*.so'] for p in Path().glob(g)}))
    data=dataset(ids,device)
    C,elapsed,lazy=calibrate(ids,data,device,out,guard,smoke)
    publish(out,'calibration')
    if not smoke:dump(out/'forecast.json',dict(remaining=guard.release(C,elapsed),deadline=guard.deadline))
    results=[]
    worst=elapsed
    for j,(s,p) in enumerate(work):
        if j and not smoke:guard.schedule(j,worst)
        guard.check(1.1*worst*(len(work)-j)+getattr(guard,'diag',1800))
        r=trajectory(ids,data,device,s,p,C,lazy,out,guard,smoke)
        saved=clock()
        publish(out,f'{s}-{p}')
        worst=max(worst,r['wall']+(clock()-saved))
        results.append(r)
    if not smoke:guard.schedule(24,worst)
    unit=16 if smoke else N
    common=min(r['steps'] for r in results)//unit*unit
    assert len(results)==(4 if smoke else 24)
    for r in results:
        guard.check()
        d=out/f"{r['seed']}-{r['branch']}"
        assert sha(d/'cycles.jsonl')==r['log_hash']
        r.update(audit(d,r,smoke))
        assert (d/f'n{common}.pt').exists()
    files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.suffix in ['.pt','.jsonl','.json'] and p.name!='external.json'}
    dump(out/'frozen.json',dict(files=files,common=common,results=results))
    for f,hsh in files.items():
        guard.check()
        assert sha(out/f)==hsh
    assert np.array_equal(hold,plan(out)[1])
    evaluate(out,results,ids,hold,device,common,guard,smoke)
    guard.check()
    dump(out/'status.json',dict(status='SMOKE_ONLY' if smoke else 'AWAITING_BILLING_VERIFICATION',seconds=clock()-t,report=sha(out/'report.json')))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['smoke','gpu'])
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    (root/'started').touch(exist_ok=False)
    try:
        with torch.no_grad():main(root,args.mode=='smoke')
    except BaseException as exc:
        dump(root/'status.json',dict(status='INCONCLUSIVE',error=type(exc).__name__))
        raise
    finally:
        publish(root,'terminal')

