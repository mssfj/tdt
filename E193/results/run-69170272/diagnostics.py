"""Descriptive replay only after verification. No forward passes or training."""
from metrics import *
from collections import defaultdict,Counter,deque
from concurrent.futures import ProcessPoolExecutor
torch.set_num_threads(1)
width=[90]+[81]*15
sizes=[7290]+[6561]*14+[810]
offset=np.cumsum([0]+sizes).tolist()
def seed_run(seed):
    modes=['cal'] if seed==193099 else policies
    rows=[];prefix=None;stream={}
    init=torch.rand(99954,generator=torch.Generator().manual_seed(seed)).numpy()
    initial=np.where(init<1/3,-1,np.where(init>=2/3,1,0)).astype('b').tobytes()
    for b in modes:
        cal=b=='cal';key=f'{seed}-{b}';d=raw/key
        if cal:
            end=c['steps'];cost=C;curves={};path=raw/'calibration.jsonl'
            assert checkpoint(raw/'cal-0.pt')[1]==initial
            sc=checkpoint(raw/'cal-0.pt')[2]
        else:
            x=next(x for x in F['results'] if x['seed']==seed and x['branch']==b)
            end=x['steps'];cost=x['cost'];curves=r['curves'][key];path=d/'cycles.jsonl'
            sc=checkpoint(d/'switch.pt')[2]
        i=accepted=flips=undo=full=suffix=physical=0
        prev=0.;w=bytearray(initial);past={};hist=[deque(maxlen=200) for _ in sizes];ed=[False]*16
        if b=='S':
            w,past,accepted,flips,undo,full,suffix,physical,prev=prefix
            i=S;ed=[True]*16
            assert w==checkpoint(d/'switch.pt')[1] and prev==x['shared']
        zeros=[w[offset[l]:offset[l+1]].count(0) for l in range(16)]
        events=defaultdict(Counter)
        windows=[] if cal else [('whole',0,end),('common',0,common),('late',curves['f75']['i'],end),('post30',S,end),('common_post30',S,common)]
        if b=='R0':windows.append(('shared30',0,S))
        last=0
        points={k:v for k,v in curves.items() if v['i']>i}
        with path.open() as file:
            for line in file:
                z=json.loads(line)
                assert sorted(a['l'] for a in z['rows'])==list(range(16))
                active=[label for label,lo,hi in windows if lo<=i<hi]
                for a in z['rows']:
                    l=a['l'];q=a['leader'];v=a['values'];choices=a['pick']
                    assert a['i']==i and a['cost']>prev and len(choices)==4
                    if b in ('R0','RA','RB','S'):
                        if i in stream:assert stream[i]==(l,a['ids'])
                        else:stream[i]=(l,a['ids'])
                    dt=a['cost']-prev;prev=a['cost']
                    ed[l]=ed[l] or i>=S or zeros[l]<128 or (len(hist[l])==200 and sum(hist[l])>=61)
                    assert ed[l]==a['edit']
                    pol='R0' if cal else 'RB' if b=='S' else b
                    assert a['policy']==pol
                    if pol=='R0':assert q==max(choices,key=lambda j:(*v[str(j)]['dg'],-j))
                    else:assert q==min(choices,key=lambda j:(v[str(j)]['ce'],j))
                    ok=v[str(q)]['dg']>[0,0];assert ok==a['accept']
                    missing=sum('dg' not in u for u in v.values())
                    assert missing==(3 if pol=='RB' else 0)
                    hist[l].append(int(not ok))
                    before=sizes[l]-zeros[l];flip=rev=reflip=0
                    if ok:
                        assert a['change']==a['top'][choices.index(q)]
                        layer,row,col,t=a['change'];old=a['old'];idx=offset[l]+row*width[l]+col
                        assert layer==l and w[idx]==old%256 and t!=old and (ed[l] or old==0)
                        flip=int(t*old==-1);rev=int(past.get(idx)==t);reflip=flip*rev
                        past[idx]=old;w[idx]=t%256;zeros[l]+=int(t==0)-int(old==0)
                        accepted+=1;flips+=flip;undo+=rev
                    else:assert a['change'] is None
                    physical+=a['physical'];full+=a['full'];suffix+=a['suffix']
                    alt=int(not ok and not missing and any(u['dg']>[0,0] for u in v.values()))
                    for label in active:
                        h=events[label,l]
                        if not h:h['start_nz']=before
                        h['trials']+=1;h['edit']+=int(ed[l]);h['physical']+=a['physical'];h['top']+=len(choices)
                        h['accepted']+=ok;h['flip']+=flip;h['reverse']+=rev;h['reflip']+=reflip
                        h['end_nz']=sizes[l]-zeros[l];h['seconds']+=dt
                        h['reject_alt_yes']+=alt;h['reject_alt_no']+=int(not ok and not missing and not alt)
                        h['reject_alt_unknown']+=int(not ok and missing>0);h['unknown_A']+=missing
                    i+=1
                dg=hashlib.sha256(w+sc).hexdigest()
                assert z['digest']==dg and z['cost']==prev and i==z['i' if cal else 'step']
                if not cal:assert accepted==z['version'] and abs(z['density']-(1-sum(zeros)/99954))<1e-12
                if b=='R0' and i==S:prefix=(w.copy(),past.copy(),accepted,flips,undo,full,suffix,physical,prev)
                if cal and i in (10560,21120,42240,84480):
                    cp='switch' if i==S else 'end' if i==84480 else str(i)
                    assert checkpoint(raw/f'cal-{cp}.pt')[0]==dg
                if not cal:
                    for f,pt in points.items():
                        if i==pt['i']:assert pt['cost']==prev and checkpoint(d/(f+'.pt'))[0]==dg
                        if f.startswith('f'):
                            limit=C*int(f[1:])/100
                            assert (i<=pt['i'])==(prev<=limit)
        assert i==end and cost==prev
        if cal:
            assert (full,suffix)==(c['full'],c['suffix'])
            continue
        assert (accepted,flips,undo,full,suffix,physical)==tuple(x[k] for k in ['accept','flips','reverse','full','suffix','physical'])
        for (label,l),h in sorted(events.items()):
            rows.append(dict(seed=seed,branch=b,window=label,layer=l,weights=sizes[l],**dict(h)))
        print('PASS',seed,b,i,accepted,flush=True)
    return rows
def summarize(rows):
    for h in rows:
        n=h['trials']
        h.update(edit_fraction=h['edit']/n,physical_mean=h['physical']/n,acceptance=h['accepted']/n,density_start=h['start_nz']/h['weights'],density_end=h['end_nz']/h['weights'],ms_per_trial=1000*h['seconds']/n)
if __name__=='__main__':
    checks()
    with ProcessPoolExecutor(3) as pool:rows=sum(pool.map(seed_run,[193099]+seeds),[])
    for by,name in [(('branch','window','layer'),'layer'),(('branch','window'),'phase'),(('seed','branch','window'),'seed_phase')]:
        groups=defaultdict(Counter)
        for h in rows:groups[tuple(h[k] for k in by)].update({k:v for k,v in h.items() if k not in ('seed','branch','window','layer')})
        result=[dict(zip(by,key),**dict(value)) for key,value in groups.items()]
        summarize(result);table(name,result)
    summarize(rows);table('seed_layer',rows)

