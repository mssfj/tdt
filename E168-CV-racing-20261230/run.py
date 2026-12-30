import os, time, json, hashlib, traceback, csv, io, platform
from pathlib import Path
start=time.monotonic()
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from v7 import cli, proposals, audit
from experiment_v59 import initial
from race import pool,strata,race,variance
cfg=json.loads(Path('config.json').read_text())
root=Path('results')
rng=np.random.default_rng

def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,allow_nan=False,ensure_ascii=False))
    tmp.replace(p)

def clock():
    torch.cuda.synchronize()
    return time.monotonic()

def metrics(z,y):
    return (z.argmax(1)==y).double(),-cross_entropy(z,y,reduction='none').double()

def diff(z,y,b):
    a=metrics(z,y)
    return torch.stack([a[i]-b[i] for i in range(2)])

def actual(net,edges,x,y,ids,chunk=256):
    parent=audit.evaluate(net,x,chunk)
    b=metrics(parent,y)
    return torch.stack([diff(audit.measured(net,[edges[i]],x,chunk),y,b) for i in ids],1).cpu().numpy()

def control(net,l,t,y,edges,vs,c,mode):
    def displacement(trace):
        return torch.stack([net.scales[l]*e.sign*trace['inputs'][l][:,e.u] for e in edges])
    sigma=1.
    if mode=='cv':
        a=displacement(net.forward(c,trace=True)).abs()
        a=a[a>0]
        sigma=float(torch.quantile(a,.5)) if a.numel() else 0.
    dz=displacement(t)
    base=metrics(t['logits'],y)[0]
    table={(v,s):(net.inject(t,l,v,s*sigma).argmax(1)==y).double()-base
           for v in vs for s in (-1,1)}
    q=torch.stack([torch.where(z>0,table[e.v,1],table[e.v,-1]) for e,z in zip(edges,dz)])
    q[dz==0]=0
    if mode=='cv': q[dz.abs()<.5*sigma]=0
    return q.cpu().numpy(),sigma

def rank(values):
    return np.argsort(-np.asarray(values),kind='stable')[:16].tolist()

def propose(net,l,t,x,y,c,edges,vs,groups,order,seed,evidence,path):
    choices={'R':rng(seed+30000).permutation(256)[:16].tolist()}
    timing={}
    stages={}
    controls={}
    observations={}
    modes=['plain','fixed','cv']
    shift=(seed//100+seed%100)%3
    for mode in modes[shift:]+modes[:shift]:
        begin=clock()
        q,sigma=(np.zeros((256,256)),0.) if mode=='plain' else control(net,l,t,y,edges,vs,c,mode)
        prep=clock()-begin
        def measure(ids,ix):
            return actual(net,edges,x[ix],y[ix],ids)
        history,d,ce=race(q,groups,order,measure,cfg['sizes'],cfg['keep'],lambda:clock()-begin)
        timing[mode]=dict(seconds=clock()-begin,prep=prep,sigma=sigma)
        choices[mode]=history[-1]['ids']
        usable=[s for s in history if s['seconds']<=cfg['wall']]
        choices[mode+'_wall']=usable[-1]['ids'][:16] if usable else choices['R']
        timing[mode]['wall_stage']=len(usable)
        stages[mode]=history
        controls[mode]=q
        observations[mode]=(d,ce)
    begin=clock()
    scores=proposals.finite_pool(net,t,l,vs,y,pool=edges)
    choices['F']=rank([scores[e]['ce'] for e in edges])
    timing['F']=dict(seconds=clock()-begin)
    if evidence is not None:
        begin=clock()
        engine=proposals.LegacySensitivity(net,l,len(x),evidence)
        _,s,_=engine.measure(x,y)
        s=s.cpu().numpy()
        choices['S']=rank([-e.sign*s[e.v,e.u] for e in edges])
        timing['S']=dict(seconds=clock()-begin)
    save(path/'frozen.json',dict(choices=choices,stages=stages,timing=timing))
    return choices,stages,controls,observations,timing

def score(ids,a,ce):
    good=a>0
    hit=int(good[ids].sum())
    return dict(best=int(a[ids].max()),miss=int(a.max()-a[ids].max()),
                precision=hit/len(ids),recall=hit/int(good.sum()) if good.any() else None,
                mean_ce_gain=float(ce[ids].mean()),first_gain=int(a[ids[0]]))

def unit(net,cp,stage,s,l,train,original):
    path=root/f'{stage}-{s}-{l}'
    path.mkdir()
    print('start',path,flush=True)
    save(path/'status.json',dict(state='running'))
    torch.cuda.reset_peak_memory_stats()
    begin=clock()
    digest=net.digest()
    seed=cfg['rng']+100*s+l
    p,c,a=np.split(rng(seed).choice(50000,1344,replace=False),[256,320])
    tx,ty=train
    x,y=tx[p],ty[p]
    edges,vs=pool(net,l,rng(seed+10000))
    assert len(set(edges))==256 and len(vs)==8
    t=net.forward(x,trace=True)
    z=t['logits']
    top=z.topk(2).values
    groups,order=strata((z.argmax(1)==y).cpu().numpy(),(top[:,0]-top[:,1]).cpu().numpy(),rng(seed+20000),cfg['sizes'])
    save(path/'ids.json',dict(parent=digest,edges=[e.tuple() for e in edges],
         groups=[g.tolist() for g in groups],order=order.tolist(),
         P=original[p].tolist(),C=original[c].tolist(),A=original[a].tolist()))
    if stage=='initial' and s==0 and l==1:
        d,_=actual(net,edges,x[:32],y[:32],range(4))
        assert np.isfinite(d).all() and net.digest()==digest
        save(root/'smoke.json',dict(passed=True,gain=d.sum(1).tolist()))
        print('smoke passed',flush=True)
    shared=clock()-begin
    choices,stages,controls,obs,timing=propose(net,l,t,x,y,tx[c],edges,vs,groups,order,seed,
        cp['evidence'][l] if 'evidence' in cp else None,path)
    peak=torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    begin=clock()
    d,ce=actual(net,edges,x,y,range(256))
    ptime=clock()-begin
    ad,ac=actual(net,edges,tx[a],ty[a],range(256))
    atime=clock()-begin-ptime
    assert net.digest()==digest
    gains=ad.sum(1)
    var={}
    shape={}
    columns=dict(id=np.arange(256),P=d.sum(1),Pce=ce.mean(1),A=gains,Ace=ac.mean(1))
    for m,q in controls.items():
        var[m]=[]
        mismatch=0
        maxce=0.
        prev=0
        ids=list(range(256))
        for n,st in zip(cfg['sizes'],stages[m]):
            v=variance(d,q,groups,order[:n])
            var[m].append(float(v.mean()))
            columns[m+str(n)]=v
            idx=np.ix_(ids,order[prev:n])
            mismatch+=int((obs[m][0][idx]!=d[idx]).sum())
            maxce=max(maxce,float(abs(obs[m][1][idx]-ce[idx]).max()))
            ids=st['ids']
            prev=n
        shape[m]=dict(d_mismatch=mismatch,max_ce_delta=maxce)
    buf=io.StringIO()
    w=csv.writer(buf)
    w.writerow(columns)
    w.writerows(zip(*columns.values()))
    save(path/'oracle.csv',buf.getvalue())
    row=dict(stage=stage,seed=s,layer=l,shared=shared,timing=timing,oracle_P=ptime,oracle_A=atime,
             proposal_peak_bytes=peak,oracle_peak_bytes=torch.cuda.max_memory_allocated(),
             variance=var,shape=shape,pool_best=int(gains.max()),
             methods={m:score(ids,gains,ac.mean(1)) for m,ids in choices.items()})
    save(path/'row.json',row)
    save(path/'status.json',dict(state='complete'))
    print('complete',path,round(clock()-start,2),flush=True)

def main():
    cli.configure()
    assert torch.cuda.is_available()
    save(root/'env.json',dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(),numpy=np.__version__,driver='580.126.09',preflight_seconds_rounded=4,
         raw={p.name:cli.sha(p) for p in Path('../tdt_mnist/data/MNIST/raw').glob('train-*-ubyte')}))
    train,_,original,_=cli.load_data('cuda')
    parents=json.loads(Path('manifest.json').read_text())
    for stage in ('initial','middle','late'):
        for s in cfg['initial' if stage=='initial' else 'historical']:
            codes,scales=initial(s)
            cp=dict(codes=codes,scales=scales,evidence=[dict(first=0.,second=0.,t=0)]*16)
            if stage!='initial':
                f=Path(f'/tmp/e168cp/s{s}-{stage}.pt')
                assert cli.sha(f)==parents[f.name]
                cp=torch.load(f,map_location='cpu',weights_only=False)
                assert cp['config']['seed']==s and torch.equal(cp['scales'],scales)
            assert cp['codes'].numel()==99954 and cp['codes'].dtype==torch.int8
            net=cli.network(cp,dict(device='cuda'))
            for l in cfg['layers']:
                unit(net,cp,stage,s,l,train,original)

if __name__=='__main__':
    try:
        main()
    except BaseException:
        save(root/'stop.json',dict(error=traceback.format_exc(),elapsed=time.monotonic()-start))
        raise
    save(root/'stop.json',dict(state='complete',elapsed=clock()-start))
