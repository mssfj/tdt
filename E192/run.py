from engine import *
import platform
def rng192(s,r,i,purpose):return np.random.default_rng([192,s,r,i,purpose])
def make_plan():
    hold=rng192(0,0,0,0).choice(train,5120,replace=False)
    avail=np.setdiff1d(train,hold)
    assert len(avail)==44880
    seq={}
    for s in range(3):
        for r in range(2):
            a=[]
            for t in range(1152):
                l=int(rng192(s,r,t//16,1).permutation(16)[t%16])
                ids=rng192(s,r,t,2).choice(avail,512,replace=False)
                a.append(dict(t=t,l=l,ids=ids,ids_sha=sig(ids),poolseed=192000+s*10+r))
            seq[f'{s}-{r}']=a
    write('plan',dict(streams=['[192,0,0,0,0] D then Q','[192,s,r,t//16,1] layer','[192,s,r,t,2] A then B','[188,192000+10*s+r,2,t] pool'],
        hold=hold,hold_sha=sig(hold),train_sha=sig(train),blocks=seq))
    return seq,hold
def regression(b,ref,batch,row,buf):
    net,h=ref
    l,t,ids=row['l'],row['t'],batch['ids']
    x,y=prepare(im,labels,ids[:256])
    h['edit']=[True]*16
    h['edit'][l]=unlock(int((net.codes[l]==0).sum()),h['last'][l],K[b.s]*704+t,704,h['edit'][l])
    debug={}
    old=trial(net,x,y,ids[:256],l,h['edit'][l],batch['poolseed'],t,4,buf,debug)
    h['last'][l]=(h['last'][l]+[int(old['change'] is None)])[-200:]
    h['age']+=int(all(h['edit']))
    assert old['pick']==row['pick'] and old['change']==row['change'] and old['edit']==row['mode']
    assert old.get('win')==(row['leader'] if row['accept'] else None)
    if row['edges']:
        assert row['edges']==debug['edges'] and np.array_equal(row['scores'],debug['score'][:len(row['edges'])])
        assert [row['stats'][i]['dg'] for i in old['pick']]==[list(v) for v in zip(old['count'],old['g'])]
        assert row['leader']==max(old['pick'],key=lambda i:(*row['stats'][i]['dg'],-i))
    assert net.digest()==row['digest'] and net.version==row['version'] and h['last']==b.h['last'] and h['age']==b.h['age'] and h['edit']==b.h['edit']
def approx(C,c):return min(1024,max(16,16*int(C/c/16)))
def calibrate(seq,lazy,prior):
    start=cpu()
    checks=[]
    for s in range(3):
        for r in range(2):
            paths=[PathState(s,r,p,lazy) for p in policies]
            for i,item in enumerate(seq[f'{s}-{r}'][:64]):
                for j in range(3):paths[(j+i)%3].step(item)
            for path in paths:checks.append(dict(name=path.name,**path.cost()))
    costs={p:sum(x['cpu'] for x in checks if x['name'].endswith(p))/384 for p in policies}
    C=costs['R0']*1024
    fixed=prior+cpu()
    # Training plus a full independent R0 trajectory, I/O margin, D evaluations and tests.
    training=6*1152*(sum(costs.values())+costs['R0'])
    base=fixed+1.25*training+160
    options=[(g,base+(18*1152//g)*8*costs['R0']) for g in (16,32,64,128,256)]
    interval=next((g for g,c in options if c<=3500),0)
    info=dict(C=C,costs=costs,checks=checks,approx={p:approx(C,v) for p,v in costs.items()},fixed=fixed,training=training,
        base=base,options=options,interval=interval,calibration_cpu=cpu()-start,lazy=lazy,plan_sha=sha('plan.json'),
        environment=dict(platform=platform.platform(),threads=torch.get_num_threads(),interop=torch.get_num_interop_threads()))
    write('calibration',info)
    print('calibrated',C,costs,interval,base,flush=True)
    return info
def compact(row):
    edges=row.pop('edges')
    scores=row.pop('scores')
    row['top']=[edges[i] for i in row['pick']]
    row['pool_sha']=sig(np.array(edges,dtype=np.int16))
    row['scores_sha']=sig(scores)
    row['topscore']=scores[row['pick']]
    return row
def point(b):
    return dict(**b.cost(),age=b.h['age'],version=b.net.version,mode=b.h['edit'],history=deepcopy(b.h['last']),digest=b.net.digest())
def train_all(seq,cal,prior):
    C=cal['C']
    paths=[PathState(s,r,p,cal['lazy']) for s in range(3) for r in range(2) for p in policies]
    refs={b.name:fork(b.s) for b in paths if b.p=='R0'}
    buf=Buffers('cpu')
    rows=defaultdict(list)
    blocks=defaultdict(list)
    weights=defaultdict(list)
    reg=log=0.
    checks=0
    for j in range(72):
        active=0
        for ix in range(18):
            b=paths[(ix+j)%18]
            if b.t>=1024 and b.elapsed>=C:continue
            active+=1
            assert b.t==j*16
            name=b.name
            for item in seq[f'{b.s}-{b.r}'][j*16:(j+1)*16]:
                row=b.step(item)
                if b.p=='R0':
                    start=cpu()
                    regression(b,refs[name],item,row,buf)
                    checks+=1
                    reg+=cpu()-start
                start=cpu()
                rows[name].append(compact(row))
                log+=cpu()-start
            start=cpu()
            blocks[name].append(point(b))
            weights[name].append(flat(b.net).numpy().copy())
            log+=cpu()-start
        if not active:break
        if (j+1)%4==0:
            print('round',j+1,'cpu',prior+cpu(),'wall',wall()-W,flush=True)
    summary={}
    start=cpu()
    for b in paths:
        name=b.name
        assert 1024<=b.t<=1152
        write('log-'+name,dict(rows=rows[name],blocks=blocks[name]))
        np.savez_compressed('states-'+name+'.npz',codes=np.stack(weights[name]))
        equal=max((x['n'] for x in blocks[name] if x['cpu']<=C),default=0)
        ratio=blocks[name][equal//16-1]['cpu']/C if equal else 0
        summary[name]=dict(**b.cost(),equal=equal,ratio=ratio,valid=.95<=ratio<=1,
            approx=cal['approx'][b.p],log_sha=sha('log-'+name+'.json'),weights_sha=sha('states-'+name+'.npz'))
    assert checks==sum(x.t for x in paths if x.p=='R0')
    assert sha('plan.json')==cal['plan_sha']
    return dict(paths=summary,reference=reg,ref_trials=checks,logging=log,storage=cpu()-start,
                cumulative=prior+cpu(),wall=wall()-W,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    W=wall()
    prior=read('prep.json')['cpu']+read('lazy.json')['cpu']
    cap=int(3600-prior)
    resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    check_parents()
    seq,hold=make_plan()
    cal=calibrate(seq,read('lazy.json')['adopt'],prior)
    write('training',train_all(seq,cal,prior))

