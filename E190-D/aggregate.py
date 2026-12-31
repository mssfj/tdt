"""E190-D aggregation. No calls to this module during the cost pilot."""
import csv,json,statistics as st,hashlib
from pathlib import Path
from collections import defaultdict
mean=st.fmean
def read(f):return json.loads(Path(f+'.json').read_text())
def table(name,rows):
    with open(name+'.csv','w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def groups(rows,*fields):
    bins=defaultdict(list)
    for r in rows:bins[tuple(r[f] for f in fields)].append(r)
    return bins
def gate(a):
    if len(a)!=3 or not all(x['valid'] for x in a):return 'INCONCLUSIVE'
    return 'candidate' if min(x['pp'] for x in a)>0 and mean(x['pp'] for x in a)>=.01 and mean(x['ce'] for x in a)<=0 else 'no'
def valid(n,total,nlayers):return n*5>=total*4 and nlayers==8
def records():
    budget=read('budget')
    for f in ['design','decisions']:
        assert hashlib.sha256(Path(f+'.json').read_bytes()).hexdigest()==budget[f]
    data=read('sealed')
    assert len(data)==budget['count']
    for i,(b,d) in enumerate(zip(read('design')['blocks'],read('decisions'),strict=True)):
        if str(i) not in data:continue
        v=data[str(i)]
        yield dict(i=i,stage=b['stage'],seed=b['s'],layer=b['l'],rep=b['r'],n=d['n'],d=d,v=v['metrics'])
def analyze(rows):
    seedrows=[]
    blocks=[]
    rates=[]
    candidates=[]
    availability=[]
    for (stage,s),rr in groups(rows,'stage','seed').items():
        levels=groups(rr,'layer')
        assert len(levels)==8
        vals=defaultdict(dict)
        def record(r,key,p,c):
            vals[key][r['i']]=(p,c)
            blocks.append(dict(stage=stage,seed=s,i=r['i'],layer=r['layer'],rep=r['rep'],effect=key,pp=p,ce=c))
        def metric(r,q,m):
            if q is None:return 0.
            v=r['v'][str(q)]
            return v['d']*100/4096 if m=='pp' else v['ce']
        def combine(r,key,func):
            record(r,key,func('pp'),func('ce'))
        eligible=[r for r in rr if r['n']>=2]
        for n in (1,2):
            a=[r for r in rr if r['n']>=n]
            nl=len(groups(a,'layer'))
            availability.append(dict(stage=stage,seed=s,minimum=n,total=len(rr),usable=len(a),rate=len(a)/len(rr),layers=nl,valid=valid(len(a),len(rr),nl)))
        for r in rr:
            d=r['d']
            for t,seq in d['groups'].items():
                for q in seq:
                    v=r['v'][str(q)]
                    cv=d['ABC'][str(q)]
                    candidates.append(dict(stage=stage,seed=s,i=r['i'],layer=r['layer'],direction=t,q=q,
                        B=cv['B'],C=cv['C'],C1024=cv['C1024'],leader=q==d['leaders'][t],accepted=cv['gates'][0],
                        pp=v['d']*100/4096,ce=v['ce'],wc=v['wc'],cw=v['cw'],
                        disagree=int(v['d']*v['ce']>0),tie=int(v['d']==0 or v['ce']==0)))
            if not r['n']:continue
            def gap(m):
                return mean(metric(r,z,m)-metric(r,f,m) for z,f in zip(d['groups']['Z'],d['groups']['F'],strict=True))
            combine(r,'G',gap)
            if r['n']<2:continue
            combine(r,'G2',gap)
            combine(r,'R0',lambda m:metric(r,d['R0']['win'],m))
        for t in 'FZU':
            pool=[r for r in eligible if t in r['d']['leaders']]
            if not pool:continue
            for idx,key in enumerate(['H','H1024','Hvote']):
                def accept(r):return int(r['d']['gates'][t][idx])
                k=sum(map(accept,pool))
                p=k/len(pool)
                rates.append(dict(stage=stage,seed=s,direction=t,gate=key,k=k,N=len(pool),rate=p,uninformative=int(k in (0,len(pool)))))
                for r in pool:
                    d=r['d']
                    a=accept(r)
                    seq=d['groups'][t]
                    def leader(m):return metric(r,d['leaders'][t],m)
                    def unif(m):return mean(metric(r,q,m) for q in seq)
                    combine(r,key+t,lambda m:(a-p)*leader(m))
                    combine(r,'real'+key+t,lambda m:a*leader(m))
                    combine(r,'vsR0'+key+t,lambda m:a*leader(m)-metric(r,d['R0']['win'],m))
                    if idx:continue
                    combine(r,'mean'+t,unif)
                    combine(r,'bestB'+t,leader)
                    combine(r,'R'+t,lambda m:leader(m)-unif(m))
                    same=[x for x in pool if x['layer']==r['layer']]
                    combine(r,'Hlayer'+t,lambda m:(a-mean(map(accept,same)))*leader(m))
                    flags=[int(d['ABC'][str(q)]['gates'][0]) for q in seq]
                    combine(r,'Hlocal'+t,lambda m:mean((ok-mean(flags))*metric(r,q,m) for q,ok in zip(seq,flags)))
        for r in eligible:
            for key in ['R','H','H1024','Hvote','Hlayer','Hlocal','realH','realH1024','realHvote','vsR0H','vsR0H1024','vsR0Hvote']:
                f,z=[vals[key+t][r['i']] for t in 'FZ']
                record(r,key,(f[0]+z[0])/2,(f[1]+z[1])/2)
                record(r,key+'_ZminusF',z[0]-f[0],z[1]-f[1])
        for key,v in vals.items():
            sub=[[v[r['i']] for r in layer if r['i'] in v] for layer in levels.values()]
            sub=[x for x in sub if x]
            p,c=[mean(mean(y[j] for y in x) for x in sub) for j in (0,1)]
            seedrows.append(dict(stage=stage,seed=s,effect=key,pp=p,ce=c,N=len(v),layers=len(sub),valid=valid(len(v),len(rr),len(sub))))
    table('effects',blocks)
    table('availability',availability)
    table('seeds',seedrows)
    table('acceptance',rates)
    table('candidates',candidates)
    table('rates',[dict(stage=h,direction=t,gate=g,rate=mean(r['rate'] for r in a),uninformative=mean(r['uninformative'] for r in a),parents=len(a)) for (h,t,g),a in groups(rates,'stage','direction','gate').items()])
    table('signs',[dict(stage=h,direction=t,N=len(a),disagree=sum(r['disagree'] for r in a),tie=sum(r['tie'] for r in a),wc=sum(r['wc'] for r in a),cw=sum(r['cw'] for r in a)) for (h,t),a in groups(candidates,'stage','direction').items()])
    summary=[]
    for (h,key),a in groups(seedrows,'stage','effect').items():
        summary.append(dict(stage=h,effect=key,pp=mean(x['pp'] for x in a),ce=mean(x['ce'] for x in a),parents=len(a),status=gate(a) if h=='late' and key in ('G','R','H') else 'descriptive'))
    table('summary',summary)
    main={k:next((r for r in summary if r['stage']=='late' and r['effect']==k),dict(status='INCONCLUSIVE')) for k in ['G','R','H']}
    Path('result.json').write_text(json.dumps(main,indent=2))
    print(main)
if __name__=='__main__':analyze(list(records()))

