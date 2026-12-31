from audit import *
import zipfile
def parent(s):
    zfile='133.zip' if s else '132.zip'
    assert sha(zfile)==('d7dfc5b136b1b631e566bd8f574197ae4bb578828aa33cc21d8f9648e45521d9' if s else '1d83a19a42c2acc072a16951dc93b3f5826e980fc02b6600792d69f8c1a12ff6')
    z=zipfile.ZipFile(zfile)
    path=next(f for f in z.namelist() if f.endswith(('s%d/'%s if s else 'runs/')+'moment_control/last.pt'))
    p=path[:-7]
    def loadq(f):
        return torch.load(io.BytesIO(z.read(p+f+'.pt')),map_location='cpu',weights_only=True)
    a,b=loadq('initial'),loadq('last')
    info=json.loads(z.read(p+'summary.json'))
    cfg=info['config']
    assert cfg==b['config'] and cfg['mode']=='moment_control' and cfg['seed']==s and cfg['seconds']==3600 and b['seconds']>=3600 and info['status']=='complete'
    c,sc=ref.initial(s)
    assert torch.equal(a['codes'],c) and torch.equal(a['scales'],sc) and torch.equal(b['scales'],sc)
    dr=np.random.default_rng(1325000+s)
    exp=np.zeros(60000,int)
    trans=Counter()
    accepted=0
    w=c.numpy()
    for step,line in enumerate(z.open(p+'steps.jsonl'),1):
        r=json.loads(line)
        assert r['step']==step
        n=cfg['stages'][r['stage']]['batch']
        ids=train[dr.choice(50000,3*n,replace=False)]
        exp[ids]+=1
        if r['accepted']:
            accepted+=1
            for j,t in zip(r['indices'],r['values']):
                assert w[j]!=t and t in [-1,0,1]
                trans[f'{w[j]}>{t}']+=1
                w[j]=t
    assert accepted==info['accepted'] and sum(trans.values())==info['changes']
    assert step==b['step']==info['steps'] and torch.equal(c,b['codes'])
    assert dr.bit_generator.state==b['data_rng']
    net=state(s,codes=c)
    write('legacy'+str(s),dict(digest=net.digest(),file=path,sha256=hashbuf(z.read(path)),steps=step,accepted=accepted,
          seconds=b['seconds'],history=dict(trans),scales=sc,density=[float((w!=0).double().mean()) for w in net.codes]))
    print('legacy',s,cpu(),flush=True)
    return c,exp,[True]*16
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CPU,(6000,6001))
    plan=read('plan.json')
    parents=[parent(s) for s in range(3)]
    pilot=read('pilot.json')
    rows=[block(f'{s}-3600-{j}',parents[s],plan) for j in range(pilot['size']) for s in range(3)]
    write('old',rows)
    print('old main',cpu(),flush=True)
    for j in range(pilot['heavy']):
        for s in range(3):
            result=block(f'{s}-3600-{j}',parents[s],plan,heavy=True)
            assert result['arms']==rows[3*j+s]['arms']
            write(f'oldheavy{3*j+s}',result)
            print(j,s,cpu(),flush=True)
    write('oldcost',dict(cpu=cpu(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

