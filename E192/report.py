"""Post-seal only. Use paired examples and then equal repetition and parent weights."""
import csv,json,hashlib,statistics as st,itertools,resource,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from time import process_time as cpu
P=['R0','RA','RB']
contrasts=[('RA','R0'),('RB','R0'),('RB','RA')]
def read(f):return json.loads(Path(f+'.json').read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def out(f,x):Path(f+'.json').write_text(json.dumps(x,indent=2,allow_nan=False))
def table(name,rows):
    if not rows:return
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def groups(rows,keys):
    result=defaultdict(list)
    for row in rows:result[tuple(row[k] for k in keys)].append(row)
    return result
def avg(rows,keys,cols):
    return [{**dict(zip(keys,key)),**{k:st.fmean(r[k] for r in a) for k in cols}} for key,a in groups(rows,keys).items()]
def summary(pred,nll,y):
    return pred==y,float(nll.mean())
def delta(x,y):
    a,b=x[0],y[0]
    wc=int((a&~b).sum())
    cw=int((~a&b).sum())
    return dict(pp=(wc-cw)*100/len(a),ce=x[1]-y[1],wc=wc,cw=cw,both_right=int((a&b).sum()),both_wrong=int((~a&~b).sum()))
def passgate(e,n=3):
    return e['pp']>=.05 and e['positive']>=n and e['ce']<=0
def label(valid,a,b,c,d):
    if not valid:return 'INCONCLUSIVE'
    if not (a and b and c) or d<0:return 'NO GO'
    return 'GO' if d>=.05 else 'STAB'
def decide(summary,established):
    d={(row['contrast'],row['point']):row for row in summary}
    verdict={}
    for p in P[1:]:
        a=d[p+'-R0','n1024']
        b=d[p+'-R0','cost']
        c=d[p+'-parent','cost']
        x=d[p+'-128','n1024']
        valid=established[p] and established['R0']
        passed=[passgate(a),passgate(b),passgate(c,2)]
        verdict[p]=dict(status=label(valid,*passed,x['pp']),valid=valid,A=a,B=b,C=c,D=x,
                        passes=passed+[x['pp']>=.05])
    go=[p for p in verdict if verdict[p]['status']=='GO']
    stable=[p for p in verdict if verdict[p]['status']=='STAB']
    rb=d['RB-RA','cost']
    options=go.copy()
    if go and stable:
        if (1 if stable[0]=='RB' else -1)*rb['pp']>=0 and (1 if stable[0]=='RB' else -1)*rb['ce']<=0:options+=stable
    def choose(policies):
        if len(policies)<2:return next(iter(policies),None)
        return 'RB' if passgate(rb) else 'RA'
    incomplete=not all(established.values())
    return dict(gates=verdict,rb_ra=rb,hold=incomplete,candidates=[] if incomplete else options,
                priority=None if incomplete else choose(options or stable),retain_only=not go and bool(stable))
def load_seal():
    seal=read('seal')
    assert sha('training.json')==seal['training_sha'] and sha('calibration.json')==seal['calibration_sha']
    assert sha('plan.json')==read('calibration')['plan_sha']
    assert len(read('training')['paths'])==18
    for k,f in seal['files'].items():assert sha(k+'.npz')==f['sha']
    return seal
def analyze_D(seal,y,tr):
    all_tr=[]
    paired=[]
    for s,r in itertools.product(range(3),range(2)):
        by={}
        for p in P:
            name=f'{s}-{r}-{p}'
            path='D-'+name
            points=seal['files'][path]['points']
            with np.load(path+'.npz') as data:
                pred,loss=data['pred'],data['nll']
            by[p]={k:summary(pred[i],loss[i],y) for i,k in enumerate(points)}
            assert np.array_equal(by[p]['parent'][0],by['R0']['parent'][0]) and by[p]['parent'][1]==by['R0']['parent'][1]
            for point,n in points.items():
                a=by[p][point]
                v=delta(a,by[p]['parent'])
                all_tr.append(dict(seed=s,rep=r,policy=p,point=point,n=n,correct=int(a[0].sum()),accuracy=float(a[0].mean()*100),absolute_ce=a[1],**v))
                if point!='parent':paired.append(dict(seed=s,rep=r,contrast=p+'-parent',point=point,**v))
            paired.append(dict(seed=s,rep=r,contrast=p+'-128',point='n1024',**delta(by[p]['n1024'],by[p]['n128'])))
        for a,b in contrasts:
            for point in list(points)[1:]:
                paired.append(dict(seed=s,rep=r,contrast=a+'-'+b,point=point,**delta(by[a][point],by[b][point])))
    table('D',all_tr)
    table('Dmean',avg(all_tr,['point','policy'],['accuracy','absolute_ce','pp','ce','n']))
    table('paired',paired)
    cols=['pp','ce','wc','cw','both_right','both_wrong']
    parents=avg(paired,['contrast','point','seed'],cols)
    overall=avg(parents,['contrast','point'],cols)
    for v in overall:
        seeds=[x for x in parents if x['contrast']==v['contrast'] and x['point']==v['point']]
        assert len(seeds)==3
        v['positive']=sum(z['pp']>0 for z in seeds)
    table('parents',parents)
    table('overall',overall)
    established={p:all(x['valid'] for name,x in tr['paths'].items() if name.endswith(p)) for p in P}
    return decide(overall,established)
def analyze_Q(seal,y,tr):
    if not seal['interval']:return
    qc=[]
    leaders=[]
    diffs=[]
    for name in tr['paths']:
        s,r,p=name.split('-')
        key='Q-'+name
        with np.load(key+'.npz') as data:pred,nll=data['pred'],data['nll']
        for i,info in enumerate(seal['files'][key]['details']):
            base=summary(pred[i,0],nll[i,0],y)
            meta=dict(seed=s,rep=r,branch=p,t=info['t'],layer=info['l'])
            vals={None:base}
            allcand=[]
            for j,q in enumerate(info['pick'],1):
                v=summary(pred[i,j],nll[i,j],y)
                vals[q]=v
                a=info['stats'][str(q)]
                row=dict(**meta,id=q,accepted=int((a['d'],a['g'])>(0,0)),**delta(v,base))
                qc.append(row)
                allcand.append(row)
            before={}
            after={}
            for h in P:
                q,ok=info['choices'][h]
                before[h]=vals[q]
                after[h]=vals[q] if ok else base
                v=delta(before[h],base)
                leaders.append(dict(**meta,rank=h,choice=q,accepted=int(ok),
                    mean_pp=st.fmean(z['pp'] for z in allcand),mean_ce=st.fmean(z['ce'] for z in allcand),
                    pre_pp=v['pp'],pre_ce=v['ce'],post_pp=v['pp']*ok,post_ce=v['ce']*ok,wc=v['wc'],cw=v['cw']))
            for a,b in contrasts:
                v=delta(before[a],before[b])
                w=delta(after[a],after[b])
                diffs.append(dict(**meta,contrast=a+'-'+b,same=int(info['choices'][a][0]==info['choices'][b][0]),
                                  pre_pp=v['pp'],pre_ce=v['ce'],post_pp=w['pp'],post_ce=w['ce']))
    table('Qall',qc)
    table('Qleaders',leaders)
    table('Qdiff',diffs)
    def both(rows,keys,cols,name):
        means=avg(rows,['seed','rep']+keys,cols)
        parents=avg(means,['seed']+keys,cols)
        table(name+'Reps',means)
        table(name+'Parents',parents)
        table(name,avg(parents,keys,cols))
    both(leaders,['rank'],['accepted','mean_pp','mean_ce','pre_pp','pre_ce','post_pp','post_ce'],'Qmean')
    both(diffs,['contrast'],['same','pre_pp','pre_ce','post_pp','post_ce'],'Qpaired')
    table('Qrejected',[dict(rank=h,kind=kind,N=len(a),pp=st.fmean(x[k] for x in a),ce=st.fmean(x[c] for x in a),
        improved=sum(x[k]>0 for x in a),harmed=sum(x[k]<0 for x in a))
        for h,seq,k,c in [(h,[x for x in leaders if x['rank']==h],'pre_pp','pre_ce') for h in P]+[('all',qc,'pp','ce')]
        for kind,a in [('accepted',[x for x in seq if x['accepted']]),('rejected',[x for x in seq if not x['accepted']])] if a])
def transitions(tr):
    endpoints=[]
    events=[]
    layers=[]
    checkpoints=[]
    for name,path in tr['paths'].items():
        s,r,p=name.split('-')
        f=read('log-'+name)
        seen={}
        flipped=set()
        with np.load(f'parent{s}.npz') as a:c=a['codes'].copy()
        off=np.cumsum([0,7290]+[81*81]*14+[810])
        assert off[-1]==len(c)
        density=lambda l:float(np.mean(c[off[l]:off[l+1]]!=0)) if l!=-1 else float(np.mean(c!=0))
        start={l:density(l) for l in range(-1,16)}
        count=defaultdict(Counter)
        begin=0
        for i,x in enumerate(f['rows'],1):
            l=x['l']
            event=dict(attempts=1,accept=int(x['accept']),missing=4-len(x['pick']))
            if x['accept']:
                _,v,u,t=x['change']
                k=off[l]+v*(90 if l==0 else 81)+u
                old=int(c[k])
                assert old==x['old'] and old!=t
                rev=old*t==-1
                event.update(flip=int(rev),close=int(t==0),open=int(old==0),undo=int(seen.get(k)==t),reflip=int(rev and k in flipped))
                seen[k]=old
                if rev:flipped.add(k)
                c[k]=t
            for j in [-1,l]:count[j].update(event)
            if i in (128,256,512,1024,path['n']):
                for j,stat in sorted(count.items()):
                    events0=dict(seed=s,rep=r,policy=p,begin=begin,end=i,layer=j,
                        **{k:stat[k] for k in ['attempts','accept','missing','flip','open','close','undo','reflip']},
                        acceptance=stat['accept']/stat['attempts'],flip_rate=stat['flip']/stat['accept'] if stat['accept'] else None,
                        density0=start[j],density1=density(j))
                    (events if j==-1 else layers).append(events0)
                start={l:density(l) for l in range(-1,16)}
                count.clear()
                begin=i
        endpoints.append(dict(name=name,**path))
        for row in f['blocks']:checkpoints.append(dict(name=name,**{k:v for k,v in row.items() if k not in ['mode','history']}))
    table('intervals',events)
    table('layers',layers)
    table('endpoints',endpoints)
    table('blocks',checkpoints)
    sums=[]
    for p in P:
        rows=[x for x in events if x['policy']==p and x['end']<=1024]
        n=sum(x['accept'] for x in rows)
        flips=sum(x['flip'] for x in rows)
        sums.append(dict(policy=p,accepted=n,acceptance=n/6144,flips=flips,flip_rate=flips/n,
                    **{k:sum(x[k] for x in rows) for k in ['open','close','undo','reflip','missing']},
                    density=st.fmean(x['density1'] for x in rows if x['end']==1024)))
    table('updates',sums)
def main():
    seal=load_seal()
    cap=int(3600-seal['cumulative'])
    assert cap>0
    resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    ids=read('plan')['hold']
    labels=np.fromfile('raw/train-labels-idx1-ubyte',np.uint8,offset=8)[ids]
    tr=read('training')
    result=analyze_D(seal,labels[:4096],tr)
    analyze_Q(seal,labels[4096:],tr)
    transitions(tr)
    out('result',result)
    out('analysis_cost',dict(cpu=cpu(),cumulative=seal['cumulative']+cpu()))
    print({p:r['status'] for p,r in result['gates'].items()})
if __name__=='__main__':main()

