"""Produce sealed per-example prediction records from the completed trajectories."""
from run import *
def net_at(s,n,weights,rows):
    block=n//16
    net=state(s,codes=torch.from_numpy(weights[block-1])) if block else fork(s)[0]
    for x in rows[16*block:n]:
        if x['accept']:commit(net,x['change'])
    if n:assert net.digest()==rows[n-1]['digest']
    return net
def checks(name,v):
    for key,path in [('log_sha',f'log-{name}.json'),('weights_sha',f'states-{name}.npz')]:
        assert sha(path)==v[key]
    tr=read('log-'+name+'.json')
    assert len(tr['rows'])==v['n'] and 1024<=v['n']<=1152
    return tr
def savepred(path,z,y):
    # Keep all classifications and individual true-class losses. No aggregate metric here.
    assert z.shape[-2]==len(y)
    ell=F.cross_entropy(z.reshape(-1,10).double(),y.repeat(z.numel()//(10*len(y))),reduction='none').view(z.shape[:-1])
    np.savez_compressed(path,pred=z.argmax(-1).numpy().astype('uint8'),nll=ell.numpy())
    return dict(sha=sha(path+'.npz'),logits=sig(z.numpy()))
def qcase(net,item,row,qx):
    ids=np.array(item['ids'])
    l=item['l']
    x,y,w,draw,base,pick,scores=source(net,Buffers('cpu'),ids,l,item['poolseed'],item['t'],True)
    es=draw[1]
    assert row['pick']==pick and row['pool_sha']==sig(np.array(es,dtype=np.int16)) and row['scores_sha']==sig(scores[:len(es)])
    xb,yb=prepare(im,labels,ids[256:])
    stats={}
    for q in pick:
        z=predict(net,x,es[q])
        d,g=dg(z,base,y)
        stats[q]=dict(A=ce(z,y),B=ce(predict(net,xb,es[q]),yb),d=d,g=g)
    choices=rankers(pick,stats)
    z=torch.stack([forward(net,qx,e) for e in [None]+[es[q] for q in pick]])
    return z,dict(t=item['t']+1,choices=choices,stats=stats,pick=pick,digest=net.digest(),l=l)
def main():
    training=read('training.json')
    prior=training['cumulative']
    limit=int(3600-prior)
    assert limit>0
    resource.setrlimit(resource.RLIMIT_CPU,(limit,limit))
    cal=read('calibration.json')
    assert sha('plan.json')==cal['plan_sha']
    plan=read('plan.json')
    hold=np.array(plan['hold'])
    dx,dy=prepare(im,labels,hold[:4096])
    qx,qy=prepare(im,labels,hold[4096:])
    paths=training['paths']
    assert len(paths)==18 and training['ref_trials']==sum(x['n'] for key,x in paths.items() if key.endswith('R0'))
    files={}
    begin=cpu()
    count=0
    for s in range(3):
        for r in range(2):
            names=[f'{s}-{r}-{p}' for p in policies]
            logs={name:checks(name,paths[name])['rows'] for name in names}
            k=min(sum(v['accept'] for v in log[:1024]) for log in logs.values())
            for name,rows in logs.items():
                stop=[0]+[i+1 for i,v in enumerate(rows) if v['accept']]
                v=paths[name]
                points=dict(parent=0,n128=128,n256=256,n512=512,n1024=1024,cost=v['equal'],approx=v['approx'],matched=stop[k])
                with np.load(f'states-{name}.npz') as a:ws=a['codes']
                logits=[]
                for n in points.values():
                    net=net_at(s,n,ws,rows)
                    logits.append(forward(net,dx))
                files['D-'+name]=dict(**savepred('D-'+name,torch.stack(logits),dy),points=points,k=k)
                count+=16*len(logits)
    dtime=cpu()-begin
    print('D sealed',dtime,flush=True)
    start=cpu()
    gap=cal['interval']
    # Keep a reserve for blinded rechecking and reduction. No outcomes enter this test.
    while gap and prior+cpu()+18*1024//gap*cal['costs']['R0']*8+120>3600:
        gap=gap*2 if gap<256 else 0
    nfull=nsuffix=0
    if gap:
        for name,v in paths.items():
            s,r,p=name.split('-')
            rows=read('log-'+name+'.json')['rows']
            with np.load('states-'+name+'.npz') as a:ws=a['codes']
            logits=[]
            details=[]
            for i in range(gap-1,1024,gap):
                net=net_at(int(s),i,ws,rows)
                z,m=qcase(net,plan['blocks'][s+'-'+r][i],rows[i],qx)
                assert m['choices'][p]==[rows[i]['leader'],rows[i]['accept']]
                assert net.digest()==rows[i-1]['digest']
                logits.append(z)
                details.append(m)
                nfull+=1+2*len(m['pick'])+4*(1+len(m['pick']))
                nsuffix+=1
            files['Q-'+name]=dict(**savepred('Q-'+name,torch.stack(logits),qy),details=details)
            print('Q sealed',name,cpu()+prior,flush=True)
    write('seal',dict(files=files,interval=gap,D_cpu=dtime,D_full=count,Q_cpu=cpu()-start,Q_full=nfull,Q_suffix=nsuffix,
         cumulative=prior+cpu(),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         training_sha=sha('training.json'),calibration_sha=sha('calibration.json')))
if __name__=='__main__':main()

