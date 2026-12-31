from audit import *
from report import table,stage
plan=read('plan.json')
rows=read('main.json')+read('old.json')
past={}
for s in range(3):
    stream=Stream(train,s)
    extra=np.zeros(60000,int)
    for line in open(root/'v2'/f'tdt{s}'/'steps.jsonl'):
        row=json.loads(line)
        i=row['i']
        if 'holdout' in row:
            ids=rng(s,3,i).choice(np.setdiff1d(train,stream.batch(i)),256,replace=False)
            assert hashbuf(ids.tobytes())==row['holdout']['ids']
            extra[ids]+=1
        if i+1 in [704*k for k in [10,29,31,[40,107,110][s]]]:
            past[s,(i+1)//704]=extra.copy()
details=[]
for r in rows:
    name=r['name']
    s,k,_=map(int,name.split('-'))
    l,ids=plan[name]
    other=past.get((s,k),np.zeros(60000,int))[ids]
    hist=read(f'proof{s}.json')[str(k)]['history'] if k!=3600 else {}
    details.append(dict(name=name,layer=l,mode='all' if r['mode'] else 'open',physical=r['physical'],
        shortage=128-r['physical'],mask=r['mask'],flips=sum(t*w==-1 for (_,v,u,t),w in zip(r['edges'],r['old'])),
        zeros=sum(t==0 for _,v,u,t in r['edges']),undo=hist.get(f'{l}/undo',0) if k!=3600 else None,
        train_min=min(r['exposure']),train_max=max(r['exposure']),d_train_mean=np.mean(r['exposure'][768:]),
        d_extra_hits=int(other[768:].sum()),d_extra_unique=int((other[768:]>0).sum()),data_sha=hashbuf(im[ids].tobytes()+labels[ids].tobytes()),
        seconds=r['seconds'],peak_kib=r['peak_kib']))
table('blocks',details)
print(cpu())

