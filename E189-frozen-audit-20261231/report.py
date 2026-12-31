from pathlib import Path
import json,itertools,statistics as st,csv
def read(f):
    return json.loads(Path(f+'.json').read_text())
def save(f,x):
    Path(f+'.json').write_text(json.dumps(x,indent=1,allow_nan=False))
def table(f,x):
    with open(f+'.csv','w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(x[0]))
        w.writeheader()
        w.writerows(x)
mean=st.mean
def stage(r):
    s,k,j=map(int,r['name'].split('-'))
    return 'old' if k==3600 else 'late' if k>31 else str(k)
def one(r,a):
    q,ok=r['arms'][a]
    v=r['D'].get(str(q),dict(d=0,wc=0,cw=0,ce=0))
    return dict(pp=v['d']*ok*100/4096,ce=v['ce']*ok,wc=v['wc']*ok,cw=v['cw']*ok,
                accept=int(ok),reject=int(not ok),miss=int(not ok and v['d']>0),harm=int(ok and v['d']<0))
def avg(v):
    return {k:mean(x[k] for x in v) for k in v[0]}
def passed(v):
    return (v['gain']>=.01 and v['pp']>=.005 and v['ce']<0 and v['deltaCE']<=0 and v['accept']>=.05
            and sum(q>0 for q in v['paired'])>=2 and min(v['paired'])>=-.01)
def stats(rows):
    arms=list(rows[0]['arms'])
    summary=[]
    bycp=[]
    effects=[]
    for g in ['10','29','31','late','old']:
        cp={}
        for s in range(3):
            rr=[r for r in rows if stage(r)==g and r['name'][0]==str(s)]
            if not rr:continue
            assert len(rr)==8
            cp[s]={}
            for a in arms:
                v=[one(r,a) for r in rr]
                u=avg(v)
                cp[s][a]=u
                dif=[x['pp']-one(r,'0000')['pp'] for x,r in zip(v,rr)]
                bycp.append(dict(stage=g,seed=s,arm=a,**u,gain=mean(dif),var_pp=st.variance(x['pp'] for x in v),var_gain=st.variance(dif)))
            for m in range(1,16):
                bits=f'{m:04b}'
                signs={a:(-1)**sum(i=='1' and j=='0' for i,j in zip(bits,a)) for a in arms}
                effects.append(dict(stage=g,seed=s,mask=bits,**{k:sum(signs[a]*cp[s][a][k] for a in arms)/2**(4-bits.count('1')) for k in ['pp','ce','accept']}))
        if not cp:continue
        assert len(cp)==3
        for a in arms:
            u=avg([c[a] for c in cp.values()])
            paired=[c[a]['pp']-c['0000']['pp'] for c in cp.values()]
            v=dict(stage=g,arm=a,**u,gain=mean(paired),paired=paired,deltaCE=u['ce']-mean(c['0000']['ce'] for c in cp.values()) if a!='0000' else 0)
            v['eligible']=g=='late' and passed(v)
            summary.append(v)
    table('arms',summary)
    table('seeds',bycp)
    table('effects',effects)
    table('contrast',[dict(stage=g,mask=m,**avg([{k:x[k] for k in ['pp','ce','accept']} for x in effects if x['stage']==g and x['mask']==m])) for g in sorted(set(x['stage'] for x in effects)) for m in sorted(set(x['mask'] for x in effects))])
    return summary
def diagnostics(rows,heavy):
    lookup={r['name']:r for r in rows}
    alt=[]
    for r in read('alt'):
        orig=lookup[r['name']]
        same=r.get('same',False)
        if same:r=orig
        for a in r['arms']:
            v,w=one(orig,a),one(r,a)
            alt.append(dict(name=r['name'],arm=a,same=same,actual=v['pp'],all_legal=w['pp'],diff=w['pp']-v['pp'],ce_diff=w['ce']-v['ce']))
    table('legal',alt)
    pool=[]
    oracle=[]
    for r in heavy:
        o=lookup[r['name']]
        assert r['arms']==o['arms'] and all(r['D'][k]==v for k,v in o['D'].items())
        for name,e in r['extra'].items():
            q=e['q']
            v=r['D'].get(str(q),dict(d=0,ce=0))
            pool.append(dict(name=r['name'],stage=stage(r),method=name,n=len(e['pool']),accepted=int(e['ok']),pp=v['d']*e['ok']*100/4096,ce=v['ce']*e['ok'],incremental=e['incremental']))
        rank=r['ranking']
        D={int(q):v['d'] for q,v in r['oracle'].items()}
        chosen=r['extra']['top4']
        got=D.get(chosen['q'],0)*chosen['ok']
        for name,subset in [('top4',rank[:4]),('rank5_8',rank[4:8]),('rank9plus',rank[8:]),('other_direction',[q^1 for q in rank]),('inside',range(2*len(rank))),('outside',range(2*len(rank),len(D))),('all',list(D))]:
            for sign in ['both','flip','nonflip']:
                qs=[q for q in subset if sign=='both' or (r['edges'][q][3]*r['old'][q]==-1)==(sign=='flip')]
                if not qs:continue
                best=max(D[q] for q in qs)
                oracle.append(dict(name=r['name'],stage=stage(r),pool=name,transition=sign,n=len(qs),positive=sum(D[q]>0 for q in qs),exists=int(best>0),best=best,realized=got,gap=max(best,0)-got,miss=int(best>0 and got<=0)))
    table('pools',pool)
    table('oracle',oracle)
    table('pooled',[dict(stage=g,method=m,**avg([{k:x[k] for k in ['n','accepted','pp','ce','incremental']} for x in pool if x['stage']==g and x['method']==m])) for g in sorted(set(x['stage'] for x in pool)) for m in sorted(set(x['method'] for x in pool))])
    table('availability',[dict(stage=g,pool=p,transition=t,blocks=len(v),**avg([{k:x[k] for k in ['n','positive','exists','best','realized','gap','miss']} for x in v])) for g,p,t in sorted(set((x['stage'],x['pool'],x['transition']) for x in oracle)) if (v:=[x for x in oracle if (x['stage'],x['pool'],x['transition'])==(g,p,t)])])
if __name__=='__main__':
    rows=read('main')+read('old')
    assert len(rows)==len(set(x['name'] for x in rows))==120
    summary=stats(rows)
    heavy=[read('audit'+str(i)) for i in range(48)]+[read('oldheavy'+str(i)) for i in range(12)]
    diagnostics(rows,heavy)
    full=rows+heavy+[r for r in read('alt') if not r.get('same')]
    costs=[read('cost'),read('oldcost')]
    total=sum(x['cpu'] for x in costs)
    assert total<28800
    winners=[v for v in summary if v['eligible']]
    assert len(winners)<=1,'Resolve any ties per protocol before publication'
    save('result',dict(verdict='GO' if winners else 'STOP',winners=winners,cpu=total,core_hours=total/3600,
         missing=sum(r['mask'] for r in rows),already_legal=sum(x.get('same',False) for x in read('alt')),
         full256=sum(c.get('unclassified/full/l0/B256',0) for r in full for c in r['calls']),
         suffix1024=sum(n for r in full for c in r['calls'] for k,n in c.items() if '/suffix/' in k)))

