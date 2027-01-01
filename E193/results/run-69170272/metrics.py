from pathlib import Path
import json,csv,hashlib,sys,math,zipfile
import numpy as np
import torch
if not __debug__:raise ValueError()
raw=Path('raw');dest=Path('report')
def read(f):return json.loads((raw/f).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,rows):
    with (dest/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def near(a,b):assert abs(a-b)<1e-10,(a,b)
p,c,g,F,r,env=[read(x+'.json') for x in ('plan','calibration','gates','frozen','report','environment')]
C=c['C']; common=r['common']; seeds=p['seeds']; policies=['R0','RA','RB','S']
S=21120
def checkpoint(f):
    with zipfile.ZipFile(f) as z:
        b=z.read(f.stem+'/data/0');sc=z.read(f.stem+'/data/1')
        return hashlib.sha256(b+sc).hexdigest(),b,sc
def checks():
    assert len(F['results'])==24 and not env['smoke'] and seeds==list(range(193001,193007))
    assert env['work']==[[s,b] for s,order in zip(seeds,p['orders']) for b in order]
    assert p['N']==704 and p['switch']==S and p['cycle']==16 and p['K']==4 and p['calibration']==193099
    assert c['steps']==84480 and 0<C<=c['wall']<=c['total']<7200
    assert read('budget-00.json')['utc']<read('rental.json')['calibration_ready_unix']+7200
    assert sha(raw/'fixture-cpu.json')==sha(raw/'fixture-cuda.json')
    assert len({(x['l'],x['old'],x['edge'][3]) for x in read('fixture-cpu.json')})==96
    assert [x['stage'] for x in g['stages']]==[0,10560,42240]
    assert all(x['rb']==x['trials']==256 and x['r0']==16 for x in g['stages'])
    for k,v in zip(('strict','lazy'),g['totals']):near(sum(x[k] for x in g['stages']),v)
    assert g['totals'][1]<g['totals'][0] and g['lazy'] and c['lazy']
    assert env['hardware']['name']=='NVIDIA GeForce RTX 5060 Ti'
    for j in range(25):
        budget=read(f'budget-{j:02}.json')
        assert budget['done']==j and budget['worst']>=c['wall']
        near(budget['required'],(24-j)*1.10*budget['worst']+4800)
    ids=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    hold=np.random.default_rng([193,0]).choice(ids,5120,replace=False)
    train=ids[~np.isin(ids,hold)]
    assert hold.tolist()==p['D']+p['Q'] and len(set(hold))==5120 and len(train)==44880
    assert hashlib.sha256(train.tobytes()).hexdigest()==p['train_sha']
    assert sha(Path('labels'))==p['raw'][1]
    y=np.fromfile('labels',dtype=np.uint8,offset=8)
    def score(z,y):
        assert np.isfinite(z).all()
        true=z[np.arange(len(y)),y];w=z.copy();w[np.arange(len(y)),y]=-np.inf
        ce=np.logaddexp.reduce(z.astype('d'),axis=1)-true
        return int((z.argmax(1)==y).sum()),float(ce.mean()),(true-w.max(1)).astype('d')
    scores={};curves=[];qs=[];timing=[]
    assert common==F['common']==min(x['steps']//704 for x in F['results'])*704
    assert {(x['seed'],x['branch']) for x in F['results']}=={(s,b) for s in seeds for b in policies}
    for x in F['results']:
        s,b=x['seed'],x['branch'];k=f'{s}-{b}';d=raw/k
        assert x['steps']%16==0 and x['steps']>=S and .95<=x['ratio']==x['cost']/C<=1
        assert x['cost']+x['discarded_probe']>C
        assert x['log_hash']==sha(d/'cycles.jsonl') and x['digest']==checkpoint(d/'f100.pt')[0]
        assert x['examples']==256*x['full']+1024*x['suffix']
        near(x['paid_execution']+x['shared'],x['cost'])
        if b=='S':
            assert sha(d/'switch.pt')==sha(raw/f'{s}-R0/switch.pt')==read(k+'/prefix.json')['hash']
            assert x['shared']==r['curves'][f'{s}-R0']['switch']['cost']
        else:assert x['shared']==0
        with np.load(d/'audit.npz') as z:
            for f in ['switch','n'+str(common),'f10','f25','f50','f75','f100']:
                a=r['curves'][k][f]
                assert a['i']%16==0 and a['cost']<=C
                if f=='switch':assert a['i']==S
                if f.startswith('n'):assert a['i']==common
                if f.startswith('f'):assert a['cost']<=C*int(f[1:])/100
                correct,ce,_=score(z[f],y[p['D']]);acc=100*correct/4096
                near(acc,a['acc']);near(ce,a['ce'])
                scores[s,b,f]=acc,ce
                curves.append(dict(seed=s,branch=b,point=f,N=a['i']/704,steps=a['i'],cost_s=a['cost'],D_correct=correct,D_acc=acc,D_ce=ce))
            q=read(k+'/Q.json');h=q['hypothetical']
            assert h['i']==x['steps'] and len(q['top'])==4
            yc=y[p['Q']]; n0,c0,m0=score(z['Q'],yc);near(c0,q['base_ce'])
            for j,v in enumerate(q['top']):
                n1,c1,m1=score(z['Q'+str(j)],yc)
                assert n1-n0==v['dg'][0];near((m1-m0).mean(),v['dg'][1]);near(c1-c0,v['ce_delta'])
                qs.append(dict(seed=s,branch=b,candidate=h['pick'][j],leader=int(h['leader']==h['pick'][j]),hypothetical_accept=int(h['accept'] and h['leader']==h['pick'][j]),base_acc=n0*100/1024,base_ce=c0,delta_correct=n1-n0,delta_margin=v['dg'][1],delta_ce=v['ce_delta']))
        timing.append(x)
    pairs=[];stats=[];go={}
    for pt,field in [('f100','paired_pp_ce'),('n'+str(common),'equal_trials')]:
        for k in ['RA-R0','RB-R0','S-R0','RB-RA','S-RA','S-RB']:
            a,b=k.split('-')
            v=np.array([np.subtract(scores[s,a,pt],scores[s,b,pt]) for s in seeds])
            np.testing.assert_allclose(v,r[field][k],rtol=0,atol=1e-10)
            for s,(da,dc) in zip(seeds,v):pairs.append(dict(point=pt,comparison=k,seed=s,pp=da,CE=dc))
            da,dc=v.mean(0);pos=int((v[:,0]>0).sum())
            if pt=='f100':
                go[k]=bool(pos>=5 and (da>=.5 and dc<0 if b=='R0' else da>=.2 and dc<=0))
                assert go[k]==r['decision']['stats'][k]['passes']
            stats.append(dict(point=pt,comparison=k,mean_pp=da,mean_ce=dc,positive=pos,min_pp=v[:,0].min(),max_pp=v[:,0].max(),min_ce=v[:,1].min(),max_ce=v[:,1].max(),pass_gate=go[k] if pt=='f100' else 'NA'))
    pick='RA' if go['RA-R0'] else None
    if go['RB-R0'] and (not pick or go['RB-RA']):pick='RB'
    if go['S-R0'] and (not pick or go['S-'+pick]):pick='S'
    assert (pick or 'NO GO')==r['decision']['selection']
    for b in policies:
        near(np.mean([scores[s,b,'f100'][0]-scores[s,b,'f75'][0] for s in seeds]),r['late_pp'][b])
        assert (r['late_pp'][b]>=.20)==(b in r['unresolved'])
    for k,v in [('curves',curves),('endpoints',[x for x in curves if x['point']=='f100']),('Q',qs),('timing',timing),('pairs',pairs),('gates',stats)]:table(k,v)
    print('Restored 24/24; D logits 168, Q candidates 96, GO and priority:',go,pick)
if __name__=='__main__':checks()

