from run import *
import csv
def save_csv(path,rows):
    with open(path,'x',newline='') as f:
        c=csv.DictWriter(f,fieldnames=rows[0])
        c.writeheader();c.writerows(rows)
table=[]
for prefix in ['dev','confirm']:
    for path in sorted(Path(prefix).glob('*.audit')):
        a=json.load(open(path));d=json.load(open(path.with_suffix('.json')))
        for arm,(trainval,q) in a['arms'].items():
            r=d['arms'][arm]
            row=dict(split=prefix,t=a['t'],s=a['s'],arm=arm,A=trainval['loss'],Q=q['loss'],native=q.get('native'),sat=d['sat'],headrank=a['rank'],zeros=a['zero'],goal=r.get('goal'))
            for name in ['steps','attempts','changes','guards','read','rc','cpu','front','setup','objective','readsec','wall','rss']:row[name]=r[name]
            row['rate']=r['changes']/max(1,r['steps'])
            for i in [0,1]:
                for name in ['rank','dead','duplicate','local']:row[name+str(i)]=q['layers'][i].get(name)
                row['trainlocal'+str(i)]=trainval['layers'][i].get('local')
            table.append(row)
save_csv('all.csv',table)
means=[];tests=[]
idx=np.random.default_rng(19699).integers(32,size=(100000,32))
for split,t in sorted(set((r['split'],r['t']) for r in table)):
    sub=[r for r in table if r['t']==t and r['split']==split]
    scores={}
    for arm in sorted(set(r['arm'] for r in sub)):
        group=[r for r in sub if r['arm']==arm]
        assert [r['s'] for r in group]==list(range(196100,196132) if split=='confirm' else (range(196000,196008) if t<2 else range(196200,196208)))
        scores[arm]=np.array([r['Q'] for r in group])
        row=dict(split=split,t=t,arm=arm,n=len(group))
        for name in ['A','Q','native','steps','attempts','changes','rate','guards','read','cpu','front','setup','objective','readsec','wall','dead0','dead1','duplicate0','duplicate1','rank0','rank1','trainlocal0','local0','trainlocal1','local1']:
            row[name]=None if group[0][name]==None else np.mean([r[name] for r in group])
        means.append(row)
    if split=='confirm':
        for name in 'PM':
            for base in ['I',name+'pi','N','F']:
                d=np.log((scores['time_'+base]+EPS)/(scores['time_'+name]+EPS))
                low=np.quantile(d[idx].mean(1),.05/16)
                tests.append(dict(task=t,method=name,base=base,D=d.mean(),improve=1-np.exp(-d.mean()),lower=low,win=bool(low>0 and d.mean()>=-np.log(.99)),noninferior=bool(low>-np.log(1.005))))
save_csv('means.csv',means)
save_csv('tests.csv',tests)
assert len(tests)==16
gate={}
for name in 'PM':
    a=[v for v in tests if v['method']==name]
    A=all(v['win'] for v in a if v['base']!='F')
    b=[v for v in a if v['base']=='F']
    gate[name]=dict(A=A,B=A and all(v['noninferior'] for v in b) and any(v['win'] for v in b))
dump('gate.json',gate)
print(gate,len(table),cpu())
