from checks import *
import traceback
def preflight(root,term):
    u=read(root/'live')
    assert os.getppid()==u['watchdog'] and os.environ['CONTAINER_ID']==u['instance']
    pulse(root)
    subprocess.run(['sha256sum','-c','SHA256SUMS'],check=True)
    version=subprocess.check_output(['codex','--version'],text=True).strip()
    subprocess.run(['codex','login','status'],capture_output=True,check=True)
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    assert torch.cuda.device_count()==1 and tuple(map(int,driver.split('.'))) >= (580,65,6)
    gpu=torch.cuda.get_device_name()
    assert gpu in ['NVIDIA GeForce RTX 5060 Ti','NVIDIA GeForce RTX 5060'] and torch.cuda.get_device_capability()==(12,0)
    assert int(torch.version.cuda.split('.')[0])>=13 and torch.cuda.is_bf16_supported(including_emulation=False)
    assert shutil.disk_usage(root).free>20*2**30
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    gate=dict(gpu=gpu,driver=driver,codex=version,cuda=torch.version.cuda,kernel=sha('src/kernels.so'),source=sha('SHA256SUMS'),vram=torch.cuda.get_device_properties(0).total_memory)
    dump(term/'hardware.json',gate)
    report=check(root,'cuda')
    pulse(root)
    ids=split()['train'];data=dataset(ids,'cuda')
    b=bp(root,PILOT,data,ids,'cuda',True)
    t=timed('cuda')
    for _ in range(10):metric(Historical(PILOT,ids,'cuda').snapshot(),get(data,ids[:5120]),'cuda')
    eval_s=(timed('cuda')-t)/10
    audit=2*48*report['audit_unit']
    overhead=2*(3*b['prep']+sum(map(len,read('lr.json')))*b['elapsed']+400*eval_s)+1200
    elapsed=time.time()-u['start']
    total=elapsed+39600+overhead
    report.update(gate,blind=dict(audit=audit,bp=b,elapsed=elapsed,overhead=overhead,forecast=total))
    dump(term/'forecast.json',report)
    assert audit<3500 and total<=45800 and max(report['peak']['reserved'],b['peak']['reserved'])<.9*gate['vram']
    assert max(row[2] for row in report['pilot_steps'])<4
    report['gate']='PASS'
    dump(term/'gate.json',report)
    dump(term/'ids.json',{k:v.tolist() for k,v in split().items()})
    shutil.copyfile('SHA256SUMS',term/'SHA256SUMS')
    pack(root,term)
def campaign(root):
    term=root/'preflight';term.mkdir()
    preflight(root,term)
    assert read(term/'gate.json')['gate']=='PASS'
    d='cuda';sets=split();ids=sets['train'];data=dataset(ids,d)
    for seed,order in zip(SEEDS,['FSC','SCF','CFS']):
        for arm in order:
            pulse(root);trajectory(root,seed,arm,data,ids,d)
        bp(root,seed,data,ids,d)
    start=timed(d)
    p=root/'audit';p.mkdir()
    qa=get(dataset(sets['Qaudit'],d),sets['Qaudit'])
    rows=[]
    for seed in SEEDS:
        for arm in 'FS':
            for at in (900,3600):
                parent=load(root/f'{seed}-{arm}/{at}.pt')
                for l in LAYERS:
                    pulse(root)
                    rows+=audit_unit(parent,seed,arm,at,l,data,ids,d,qa)
                    dump(p/'data.json',rows)
                    assert timed(d)-start<3600
    decision=select(rows) # freeze before any branch
    dump(p/'selection.json',decision)
    dump(p/'clock.json',dict(seconds=timed(d)-start))
    assert timed(d)-start<=3600
    pack(root,p)
    factor=decision['winner'];short=dict(status='STOP')
    if factor:
        for seed in SEEDS:
            parent=load(root/f'{seed}-F/900.pt')
            for side in ([0,1] if seed%2 else [1,0]):
                trajectory(root,seed,'LR'[side],data,ids,d,parent,factor,side)
        qa=get(dataset(sets['Qbranch'],d),sets['Qbranch'])
        pairs=[[metric(load(root/f'{seed}-{a}/600.pt'),qa,d) for a in 'LR'] for seed in SEEDS]
        gains=[x['ce']-y['ce'] for x,y in pairs]
        short=dict(pairs=pairs,gains=gains,mean=float(np.mean(gains)),status='SUPPORT' if sum(x>0 for x in gains)>=2 and np.mean(gains)>0 else 'STOP')
    results=evaluate(root,sets,d)
    dump(root/'terminal/results.json',dict(main=results,diagnostic=decision,branch=short))
def main(root):
    p=root/'terminal';p.mkdir()
    try:
        campaign(root)
        status='COMPLETE_PENDING_REPLAY'
    except BaseException:
        (p/'error.txt').write_text(traceback.format_exc())
        status='BLOCKED'
    dump(p/'status.json',dict(status=status,time=time.time(),archives={f.name:f.read_text() for f in root.glob('*.sha256')}))
    pack(root,p)
    if status=='BLOCKED':raise RuntimeError(status)
if __name__=='__main__':
    mode,path=sys.argv[1:];root=Path(path)
    if mode=='smoke':
        root.mkdir();smoke(root)
    elif mode=='gpu':main(root)
    else:raise ValueError(mode)
