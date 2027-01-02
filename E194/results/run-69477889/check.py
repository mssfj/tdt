"""Invoke from the pinned E194 source after replay.py. Output directory must exist."""
import sys,os,csv
from pathlib import Path
sys.path.insert(0,os.getcwd())
from runner import *
root,out=map(Path,sys.argv[1:])
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def mean(v):return sum(v)/len(v)
def stamp(path):return (root/path).stat().st_mtime
s=read(root/'terminal/status.json')
g=read(root/'preflight/gate.json')
assert len(s['archives'])==21 and g['source']==sha('SHA256SUMS') and fingerprint()==read('splits.json')
assert g['gate']=='PASS' and g['all6']==96 and set((k,l) for k,l,_ in g['pilot_steps'])==set((k,l) for k in range(3) for l in range(16))
b=g['blind']
assert g['gpu'].endswith('5060 Ti') and float(g['cuda'])>=13 and tuple(map(int,g['driver'].split('.')))>=(580,65,6)
assert b['audit']==96*g['audit_unit']<3500 and b['elapsed']+39600+b['overhead']==b['forecast']<=45800
assert max(t for k,l,t in g['pilot_steps'])<4 and max(g['peak']['reserved'],b['bp']['peak']['reserved'])<.9*g['vram']
assert s['time']-1798846110<46800 and read(root/'audit/clock.json')['seconds']<3600
assert stamp('194099-P/info.json')<=stamp('preflight/gate.json')
result=read(root/'terminal/results.json');audit=read(root/'audit/data.json')
assert len(set((r['seed'],r['parent'],r['at'],r['l'],r['factor']) for r in audit))==len(audit)==360
order=[f'{seed}-{a}' for seed,seq in zip(SEEDS,['FSCP','SCFP','CFSP']) for a in seq]
short=[f'{seed}-{a}' for seed,seq in zip(SEEDS,['LR','RL','LR']) for a in seq]
paths=['preflight/gate.json']+[n+'/info.json' for n in order]+['audit/selection.json']+[n+'/info.json' for n in short]+['terminal/results.json']
assert list(map(stamp,paths))==sorted(map(stamp,paths))
assert set(s['archives'])=={n+'.tar.gz.sha256' for n in order+short+['194099-P','audit','preflight']}
split_ids=split()['train'];rows=[];eligible=[]
for j,(factor,left,right) in enumerate(FACTORS):
    differences=[]
    for seed in SEEDS:
        block=[r for r in audit if r['factor']==factor and r['seed']==seed]
        expected={(a,t,l) for a in ('F' if factor=='memory' else 'FS') for t in [900,3600] for l in LAYERS}
        assert {(r['parent'],r['at'],r['l']) for r in block}==expected
        for r in block:
            x,y=r['arms']
            expected_hash=h(np.concatenate(triple(split_ids,256,np.random.default_rng([194,1,seed,r['at'],r['l']]))))
            assert x['ids']==y['ids']==expected_hash and x['pool']==y['pool']
            assert [x['kind'],y['kind']]==[left,right]
            if factor in ('adopt','guard','width','equal_calls'):assert x['ix']==y['ix'] and x['targets']==y['targets']
            if factor in ('adopt','guard'):assert x['losses']==y['losses'] and x['q']==y['q']
            for a in (x,y):
                ev=a['ev'];q=a['q']
                assert q==a['losses'].index(min(a['losses']))
                ok=bool(a['changes'][0]) and (a['kind']=='none' or (ev>[0,0] if a['kind']=='class' else ev[1]<ev[0]))
                assert a['accept']==ok and a['selected']==a['ce'][0]-a['ce'][q] and a['improved']==int(a['accepted']>0)
        delta_s=mean([r['arms'][1]['gain_s']-r['arms'][0]['gain_s'] for r in block])
        differences.append(delta_s)
        for side in (0,1):
            group=[r['arms'][side] for r in block]
            rows.append(dict(factor=factor,seed=seed,side=side,kind=group[0]['kind'],units=len(group),paired_gain_per_s=delta_s,**{k:mean([a[k] for a in group]) for k in ('oracle','selected','accepted','improved','accept','gain_s','seconds','audit_seconds')}))
    if mean(differences)>0 and sum(x>0 for x in differences)>=2:eligible.append((mean(differences),-j,factor))
choice=max(eligible)[2];assert choice==result['diagnostic']['winner']
table('audit.csv',rows)
weights=[];curves=[];final=[];timing=[]
for n in order+short:
    p=root/n;info=read(p/'info.json');seed=int(n[:6]);arm=n[-1]
    assert info['seed']==seed and info['arm']==arm
    a=load(p/'0.pt')
    if arm in 'LR':
        assert info['side']=='LR'.index(arm) and info['factor']==choice
        par=load(root/f'{seed}-F/900.pt')
        assert torch.equal(a['codes'],par['codes']) and a['rng']==par['rng'] and a['stage']==1
    else:assert all(torch.equal(a[k],z) for k,z in zip(('codes','scale'),ref.initial(seed)))
    if arm=='P':
        labels=list(range(info['epochs']+1))
        count=labels[-1]*(len(split_ids)//128);end=info['elapsed'];attempts=count;accepted=''
    else:
        limit=600 if arm in 'LR' else 3600
        labels=[t for t in (0,1,5,10,30,60,120,300,600,900,1200,1800,2400,3000,3600) if t<=limit]
        count=info['n'];end=info['end'];attempts=accepted=0
        assert not info['mini'] and info['limit']==limit and .99*limit<=end<=limit<=info['wall']
        with (p/'steps.jsonl').open() as f:
            for i,line in enumerate(f):
                attempts+=1
                if i>=count:continue
                r=json.loads(line);accepted+=int(r['accept'])
                if arm in 'LR':assert r['kind']==spec(choice,info['side']) and len(r['losses'])==7
                if arm in 'SC' and r['pick']:
                    assert r['pick']==sorted(r['pick'],key=lambda k:(-r['scores'][r['pick'].index(k)],k))
        assert count<=attempts<=count+1
    prev=-1
    for k in labels:
        cp=load(p/f'{k}.pt');t=cp['seconds']
        assert prev<t and (arm=='P' or k==labels[-1] or t>=k)
        prev=t
        assert cp['version194']==1 and cp['code_hash']==tracehash(cp['codes']) and torch.equal(cp['scale'],a['scale']) and sign(cp['codes'])
        if arm=='F' and k in [30,900]:
            post=load(p/f'{k}post.pt')
            assert post['stage']==cp['stage']+1 and not post['mem'] and len(cp['mem'])==16 and post['code_hash']==cp['code_hash'] and post['rng']==cp['rng']
    if arm!='P':assert t==end
    weights.append(dict(name=n,init=a['code_hash'],final=cp['code_hash'],scale=tracehash(cp['scale']),final_bytes=cp['bytes'],nonzero=int(cp['codes'].count_nonzero())))
    timing.append(dict(name=n,completion_unix=stamp(n+'/info.json'),steps=count,attempts=attempts,accepted=accepted,end=end,wall=info.get('wall',end),prep=info.get('prep',''),**info['peak']))
    if arm in 'LR':
        metric=result['branch']['pairs'][SEEDS.index(seed)]['LR'.index(arm)]
        final.append(dict(seed=seed,arm=arm,split='Qbranch',**metric,time=end,updates=count,Vsel_label='',selected_D2_acc='',selected_D2_ce='',first_CE05=''))
        continue
    data=result['main'][n];best=data['secondary']
    assert data['final']==next(r for r in data['curve'] if r['label']==str(labels[-1]))
    assert data['first_D2_CE_le_05']==next((r['seconds'] for r in data['curve'] if r['D2']['ce']<=.5 and r['label'].isdigit()),None)
    final.append(dict(seed=seed,arm=arm,split='D2',**data['final']['D2'],time=end,updates=count,Vsel_label=best['label'],selected_D2_acc=best['D2']['acc'],selected_D2_ce=best['D2']['ce'],first_CE05=data['first_D2_CE_le_05']))
    for r in data['curve']:
        curves.append(dict(name=n,label=r['label'],seconds=r['seconds'],updates=r['updates'],D2_acc=r['D2']['acc'],D2_ce=r['D2']['ce'],Vsel_acc=r['Vsel']['acc'],Vsel_ce=r['Vsel']['ce']))
for file,rows in [('weights',weights),('timing',timing),('curves',curves),('endpoints',final)]:table(file+'.csv',rows)
dump(out/'decision.json',dict(audit=result['diagnostic'],branch=result['branch']))
dump(out/'gate.json',g)
print('PASS supplementary audit')

