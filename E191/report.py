"""Post-barrier reductions only. No calls from run.py."""
from audit import *
import statistics as st,csv
mean=st.fmean
P=['R0','RA','RB']
pairs=[('RB','R0'),('RA','R0'),('RB','RA')]
def table(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def gate(rows,n):
    if n!=128 or len(rows)!=3:return 'INCONCLUSIVE'
    return 'planning candidate' if min(r['pp'] for r in rows)>0 and mean(r['pp'] for r in rows)>=.05 and mean(r['ce'] for r in rows)<=0 else 'STOP'
def endpoint(z,y):
    return dict(correct=int((z.argmax(1)==y).sum()),accuracy=100*float((z.argmax(1)==y).double().mean()),ce=float(F.cross_entropy(z.double(),y)))
def delta(z,z0,y):
    m=metrics(z,z0,y)
    return dict(pp=100*m['d']/len(y),ce=m['ce'],wc=m['wc'],cw=m['cw'])
def paired(v,x):
    return dict(pp=v['pp']-x['pp'],ce=v['ce']-x['ce'])
def reduce_by(rows,keys,cols):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [{**dict(zip(keys,k)),**{c:mean(r[c] for r in g) for c in cols}} for k,g in groups.items()]
def main():
    done=read('complete.json')
    b=read('budget.json')
    n,g=b['n'],b['interval']
    assert len(set(done['branches']))==18 and done['r0_checks']==6*n
    assert b['plan_sha']==sha('plan.json') and done['predictions']==sha('predictions.npz')
    plan=read('plan.json')
    hold=np.array(plan['hold'])
    yd,yq=torch.tensor(labels[hold],dtype=torch.long).split([4096,1024])
    data=np.load('predictions.npz')
    byname={name:read('traj-'+name+'.json') for name in done['branches']}
    for name,branch in byname.items():
        assert len(branch['rows'])==n and done['logs'][name]==sha('traj-'+name+'.json')
    ends=[]
    rep=[]
    cand=[]
    qrows=[]
    qdiff=[]
    trans=[]
    costs=[]
    zero=dict(pp=0.,ce=0.,wc=0,cw=0)
    for s in range(3):
        for r in range(2):
            end={}
            for p in P:
                name=f'{s}-{r}-{p}'
                key=dict(seed=s,rep=r,branch=p)
                traj=byname[name]
                rows=traj['rows']
                initial=torch.from_numpy(data[name+'-initial'])
                assert np.array_equal(initial.numpy(),data[f'{s}-0-R0-initial'])
                z=end[p]=torch.from_numpy(data[name+'-end'])
                a=endpoint(initial,yd)
                changes=[row for row in rows if row['change']]
                cn=Counter(f"{x['old']}>{x['change'][3]}" for x in changes)
                summary=dict(**key,initial_correct=a['correct'],initial_accuracy=a['accuracy'],initial_ce=a['ce'],
                    **endpoint(z,yd),**{('delta_ce' if k=='ce' else k):v for k,v in delta(z,initial,yd).items()},accepted=len(changes),accept=len(changes)/n,reject=n-len(changes),
                    missing=sum(x['missing'] for x in rows),flips=sum(x['flip'] for x in changes),
                    flip_share=sum(x['flip'] for x in changes)/max(1,len(changes)),undo=sum(x['undo'] for x in changes),
                    reflip=sum(x['reflip'] for x in changes),A_wc=sum(x['stats'][str(x['choices'][p][0])]['wc'] for x in changes),
                    A_cw=sum(x['stats'][str(x['choices'][p][0])]['cw'] for x in changes))
                ends.append(summary)
                trans.append(dict(**key,**{f'{i}>{j}':cn[f'{i}>{j}'] for i in [-1,0,1] for j in [-1,0,1] if i!=j}))
                for role,sec in traj['time'].items():
                    shadow=(role=='B' and p!='RB') or (role=='CE_A' and p!='RA')
                    op=not shadow and role not in ['Q','D','reference']
                    full=traj['count'][role]
                    suffix=traj['count'].get({'proxy':'suffix','reference':'ref_suffix'}.get(role,''),0)
                    costs.append(dict(**key,role=role,op=int(op),shadow=int(shadow),seconds=sec,full=full,suffix=suffix,
                         examples=full*256+suffix*1024))
                for t in range(g,n+1,g):
                    row=rows[t-1]
                    zs=torch.from_numpy(data[name+f'-q{t}'])
                    assert len(zs)==1+len(row['pick'])
                    vals={q:delta(v,zs[0],yq) for q,v in zip(row['pick'],zs[1:])}
                    for q,v in vals.items():cand.append(dict(**key,t=t,q=q,**v))
                    mu={m:mean(x[m] for x in vals.values()) for m in zero} if vals else zero
                    pre={}
                    post={}
                    for h,(q,ok) in row['choices'].items():
                        pre[h]=vals.get(q,zero)
                        post[h]=pre[h] if ok else zero
                        qrows.append(dict(**key,t=t,rank=h,leader=q,accepted=int(ok),**{'mean_'+k:v for k,v in mu.items()},
                            **{'pre_'+k:v for k,v in pre[h].items()},**{'post_'+k:v for k,v in post[h].items()}))
                    for h,j in pairs:
                        qdiff.append(dict(**key,t=t,contrast=h+'-'+j,same=int(row['choices'][h][0]==row['choices'][j][0]),
                            **{'pre_'+k:v for k,v in paired(pre[h],pre[j]).items()},**{'post_'+k:v for k,v in paired(post[h],post[j]).items()}))
            for h,j in pairs:rep.append(dict(seed=s,rep=r,contrast=h+'-'+j,**delta(end[h],end[j],yd)))
    seeds=reduce_by(rep,['seed','contrast'],['pp','ce','wc','cw'])
    overall=reduce_by(seeds,['contrast'],['pp','ce','wc','cw'])
    for row in overall:
        c=row['contrast']
        row['decision']=gate([v for v in seeds if v['contrast']==c],n) if c.endswith('R0') else 'descriptive'
    table('endpoints',ends)
    table('branches',reduce_by(ends,['branch'],['accuracy','ce','pp','accept','flip_share','undo','reflip','wc','cw','A_wc','A_cw']))
    table('transitions',trans)
    table('reps',rep)
    table('parents',seeds)
    table('overall',overall)
    table('Q',qrows)
    table('Qdiff',qdiff)
    table('Qall',cand)
    for key in [[],['branch'],['seed']]:
        suffix=''.join(key)
        table('Qleaders'+suffix,reduce_by(qrows,key+['rank'],['accepted','mean_pp','mean_ce','pre_pp','pre_ce','post_pp','post_ce']))
        table('Qpairs'+suffix,reduce_by(qdiff,key+['contrast'],['same','pre_pp','pre_ce','post_pp','post_ce']))
    table('costs',costs)
    breakdown=[]
    for p in P:
        for role in ['proxy','gateA','CE_A','B','rank','update','reference','Q','D','shadow','operational','total']:
            a=[x for x in costs if x['branch']==p and (role==x['role'] or role=='total' or role=='shadow' and x['shadow'] or role=='operational' and x['op'])]
            breakdown.append(dict(branch=p,role=role,**{k:sum(x[k] for x in a) for k in ['seconds','full','suffix','examples']}))
    table('breakdown',breakdown)
    op={x['branch']:x['seconds'] for x in breakdown if x['role']=='operational'}
    base=next(x['seconds'] for x in breakdown if x['role']=='reference' and x['branch']=='R0')
    write('result',dict(contrasts=overall,operational=op,vs_operational_R0={k:v/op['R0'] for k,v in op.items()},
        vs_reference_trial={k:v/base for k,v in op.items()},CPU=done['cpu'],core_hours=done['cpu']/3600))
    print(overall)
if __name__=='__main__':main()

