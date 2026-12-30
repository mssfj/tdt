"""Supervised exploration. The CPU smoke path never measures S or uses CUDA."""
import os, sys, time, tempfile, signal, platform
from pathlib import Path
from common import HERE,ROOT,PLAN,PARENTS,read,save,sha,key

def arm(deadline,parent):
    import ctypes
    if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=parent:
        raise RuntimeError('Missing Linux supervisor')
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()))

if __name__=='__main__':
    started = time.monotonic()
    from common import sources
    ledger = read(ROOT/'budget.json')
    last = ledger['attempts'][-1]
    if last['state']!='reserved' or ledger['source']!=sources():
        raise RuntimeError('Use run.py explore')
    deadline = float(sys.argv[1])
    if deadline-started>last['reserved'] or deadline<=started:
        raise RuntimeError('Bad clock')
    arm(deadline,int(sys.argv[2]))

import numpy as np
import torch
from v7 import cli, proposals, audit
from experiment_v59 import initial
from selection import pool,generated,designs,rank,rng

def parent(stage,seed,device):
    codes,scales = initial(seed)
    cp = dict(codes=codes,scales=scales,evidence=[dict(first=0.,second=0.,t=0) for _ in range(16)])
    if stage!='initial':
        p = HERE/'parents'/f's{seed}-{stage}.pt'
        if sha(p)!=PARENTS[p.name]:
            raise ValueError('Parent hash')
        cp = torch.load(p,map_location='cpu',weights_only=False)
        if cp['config']['seed']!=seed or not torch.equal(cp['scales'],scales):
            raise ValueError('Parent identity')
    if cp['codes'].numel()!=99954 or cp['codes'].dtype!=torch.int8 or len(cp['evidence'])!=16:
        raise ValueError('Parent format')
    return cli.network(cp,dict(device=device)),cp['evidence']

def now(net):
    net.meter.sync()
    return time.monotonic()

def ordinary(net,edges,x):
    base = audit.evaluate(net,x,256)
    return base,torch.stack([audit.measured(net,[e],x,256) for e in edges])

def cached(net,edges,x):
    t = net.forward(x,trace=True)
    z = t['logits']
    out = z.expand(len(edges),-1,-1).clone()
    # inputs[last] is decoded A8 following the final RMSNorm.
    v,u,s = torch.tensor([(e.v,e.u,e.sign) for e in edges],device=x.device).T
    out[torch.arange(len(edges),device=x.device),:,v] += (
        net.scales[net.last]*s[:,None]*t['inputs'][net.last][:,u].T)
    return z,out

def difference(pair,y):
    z,out = pair
    if not torch.isfinite(out).all() or not torch.isfinite(z).all():
        raise ValueError('nonfinite logits')
    return ((out.argmax(-1)==y).to(torch.int8)-(z.argmax(-1)==y).to(torch.int8)).cpu().numpy()

def compare(fast,ref,y):
    delta = (fast[1]-ref[1]).abs()
    return dict(d_mismatch=int((difference(fast,y)!=difference(ref,y)).sum()),
                logit_mismatch=int((delta!=0).sum()),max_abs=float(delta.max()),
                compared=int(delta.numel()//delta.shape[-1]))

def propose(net,edges,l,x,y,evidence,seed,times,check_fast,fixture):
    t = now(net)
    if fixture:
        if x.is_cuda:
            raise ValueError('No fixture on GPU')
        order = list(range(len(edges)))
    else:
        engine = proposals.LegacySensitivity(net,l,len(x),evidence)
        _,q,_ = engine.measure(x,y)
        q = q.cpu().numpy()
        if not np.isfinite(q).all():
            raise ValueError('S score')
        order = np.argsort([e.sign*q[e.v,e.u] for e in edges],kind='stable').tolist()
        del engine
    times['S'] = now(net)-t
    t = now(net)
    trace = net.forward(x,trace=True)
    activity = (trace['inputs'][l]!=0).float().mean(0).cpu().numpy()
    subsets = generated(order,activity[[e.u for e in edges]],seed,l==net.last)
    times['generation'] = now(net)-t
    t = now(net)
    samples = designs(trace['logits'].cpu().numpy(),y.cpu().numpy(),seed)
    times['design'] = now(net)-t
    choices = {'S':order[:16]}
    mat,checks,shape = {},{},{}
    for name,(idx,weights,blocks) in samples.items():
        t = now(net)
        bx,by = x[idx],y[idx]
        times['slice_'+name] = now(net)-t
        if l==net.last and check_fast:
            t = now(net)
            fast = cached(net,edges,bx)
            fd = difference(fast,by)
            times['fast_'+name] = now(net)-t
        t = now(net)
        ref = ordinary(net,edges,bx)
        d = difference(ref,by)
        times['ordinary_'+name] = now(net)-t
        if l==net.last and check_fast:
            t = now(net)
            checks[name] = compare(fast,ref,by)
            times['check_'+name] = now(net)-t
            if checks[name]['d_mismatch']==0:
                d = fd
        mat[name] = d
        for group,ids in subsets.items():
            for mode in ('mean','cover','J'):
                label = '/'.join((group,name,mode))
                t = now(net)
                choices[label] = rank(d,ids,weights,blocks,mode,seed+4)
                times[label] = now(net)-t
    for name in ('boundary','stratified'):
        shape[name] = dict(compared=mat[name].size,
                           mismatch=int((mat[name]!=mat['P'][:,samples[name][0]]).sum()))
    design = {k:dict(ix=i.tolist(),weights=w.tolist(),blocks=[b.tolist() for b in bs])
              for k,(i,w,bs) in samples.items()}
    return dict(choices=choices,subsets=subsets,order=order,design=design,
                cache=checks,shape=shape),mat

def unit(root,item,net,evidence,train,original,check_fast=True,fixture=False):
    stage,s,l = item
    path = Path(tempfile.mkdtemp(prefix='.'+key(item)+'-',dir=root))
    seed = 1690000+100000*('initial','middle','late').index(stage)+100*s+l
    tx,ty = train
    if tx.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = now(net)
    digest = net.digest()
    p,a = np.split(rng(seed).choice(len(tx),1280,replace=False),[256])
    x,y = tx[p],ty[p]
    edges,vs = pool(net.codes[l].cpu().numpy(),l,seed)
    if fixture:
        if tx.is_cuda:
            raise ValueError('CPU fixture only')
        edges = edges[:24]
    if len(set(edges))!=len(edges):
        raise ValueError('duplicates')
    times = dict(shared=now(net)-t0)
    if len(edges)>16:
        frozen,mat = propose(net,edges,l,x,y,evidence[l],seed,times,check_fast,fixture)
    else:
        frozen,mat = dict(choices={'all':list(range(len(edges)))},cache={},shape={}),{}
    frozen.update(item=item,seed=seed,parent=digest,edges=[e.tuple() for e in edges],
                  receivers=vs,P=original[p].tolist(),A=original[a].tolist(),fixture=fixture)
    t = now(net)
    save(path/'frozen.json',frozen)
    np.savez(path/'proposal.npz',**mat)
    times['freeze'] = now(net)-t
    peak = torch.cuda.max_memory_allocated() if tx.is_cuda else None
    if tx.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    t = now(net)
    ad = (difference(ordinary(net,edges,tx[a]),ty[a]) if edges
          else np.zeros((0,1024),dtype=np.int8))
    times['audit_A'] = now(net)-t
    if net.digest()!=digest:
        raise RuntimeError('Parent changed')
    t = now(net)
    np.save(path/'A.npy',ad)
    save(path/'oracle.json',dict(A=ad.sum(1).tolist(),count=len(edges)))
    hashes = {f.name:sha(f) for f in path.iterdir() if f.is_file()}
    times['evidence'] = now(net)-t
    save(path/'done.json',dict(hashes=hashes,times=times,elapsed=now(net)-t0,
          proposal_peak=peak,audit_peak=torch.cuda.max_memory_allocated() if tx.is_cuda else None))
    path.rename(root/key(item))
    return any(v['d_mismatch'] for v in frozen['cache'].values())

def smoke():
    from report import verify
    cli.configure()
    x = torch.randn((1280,90),generator=torch.Generator().manual_seed(169))
    y = torch.arange(1280)%10
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for stage in ('initial','middle','late'):
            if stage!='initial' and not (HERE/'parents'/f's0-{stage}.pt').exists():
                print('skip optional restored parent',stage)
                continue
            net,ev = parent(stage,0,'cpu')
            for l in ((15,13) if stage=='initial' else (15,)):
                item = (stage,0,l)
                unit(root,item,net,ev,(x,y),torch.arange(len(y)),fixture=True)
                f,done,a = verify(root,item,fixture=True)
                print('smoke',item,len(a),f['cache'],f['shape'])
    print('CPU smoke OK. Synthetic data and ID order only. No LegacySensitivity or GPU.')

def main():
    from report import verify
    cli.configure()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    raw = cli.HERE/'data/MNIST/raw'
    env = dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
               python=platform.python_version(),numpy=np.__version__,parents=PARENTS,
               raw={p:sha(raw/p) for p in ('train-images-idx3-ubyte','train-labels-idx1-ubyte')})
    if (ROOT/'env.json').exists() and read(ROOT/'env.json')!=env:
        raise RuntimeError('Different environment')
    save(ROOT/'env.json',env)
    for n,h in PARENTS.items():
        if sha(HERE/'parents'/n)!=h:
            raise ValueError(n)
    train,_,original,_ = cli.load_data('cuda')
    torch.cuda.synchronize()
    log = ROOT/f"setup-{len(ledger['attempts'])}.json"
    setup = dict(import_and_data=time.monotonic()-started,parents={})
    save(log,setup)
    fast = True
    current = None
    for item in PLAN:
        stage,s,l = item
        if (ROOT/key(item)).exists():
            f,_,_ = verify(ROOT,item)
            fast &= not any(v['d_mismatch'] for v in f['cache'].values())
            continue
        if current!=(stage,s):
            t = time.monotonic()
            net,ev = parent(stage,s,'cuda')
            current = stage,s
            setup['parents'][stage] = now(net)-t
            save(log,setup)
        print('begin',item,'remaining',round(deadline-time.monotonic(),3),flush=True)
        mismatch = unit(ROOT,item,net,ev,train,original,fast)
        fast &= not mismatch
        print('complete',item,'cache eligible',fast,flush=True)

if __name__=='__main__':
    main()
