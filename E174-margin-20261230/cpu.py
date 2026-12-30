import sys,os,json,time,signal,csv
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
E=Path('../E173-transfer-20261230')
sys.path.insert(0,str(E))
clock=time.monotonic
start=clock()
if __name__=='__main__':
    mode=sys.argv[1]
    budget=Path('budget.json')
    book=json.loads(budget.read_text()) if budget.exists() else {}
    left=600-sum(book.values())
    if left<2 or mode in book: raise RuntimeError('HOLD')
    book[mode]=left
    budget.write_text(json.dumps(book))
    signal.setitimer(signal.ITIMER_REAL,left-1)
import study as p
from study import np,torch,audit,sha,save,check,read,pack,unpack
names='Cross Margin Count FairS IDplus IDminus HighS Shuffle Uniform'.split()

def margin(z,y):
    wrong=z.clone()
    wrong[torch.arange(len(y)),y]=-torch.inf
    w,idx=wrong.max(1)
    return (z[torch.arange(len(y)),y]-w).double().numpy(),(y<idx).numpy()
def pick(c,g):
    order=np.lexsort((np.arange(len(c)),-g,-c))
    _,idx=np.unique(order//2,return_index=True)
    return order[np.sort(idx)[:16]]
def predict(m,tie,correct,dm):
    z=m+dm
    return ((z>0)|((z==0)&tie)).astype(np.int8)-correct,int((z==0).sum())

def propose(net,l,x,y,row,j):
    t=clock()
    tr=net.forward(x,trace=True)
    z=tr['logits']
    m,tie=margin(z,y)
    correct=(z.argmax(1)==y).numpy().astype(np.int8)
    check(np.array_equal((m>0)|((m==0)&tie),correct),'parent')
    prep=clock()-t
    t=clock()
    _,v,u,s=np.array(row['edges']).T
    dz=(tr['inputs'][l][:,u].T.contiguous()*net.scales[l]*torch.tensor(s[:,None],dtype=torch.float32)).numpy()
    amp=np.abs(dz).astype(float)
    rec=row['receivers']
    group=np.array([rec.index(int(a)) for a in v])
    idx=2*group[:,None]+(dz>0)
    table=np.zeros((16,len(m)))
    delta=np.zeros(8)
    for k,r in enumerate(rec):
        vals=amp[group==k]
        vals=vals[vals>0]
        if not len(vals): continue
        delta[k]=np.median(vals)
        for sign in (-1,1):
            val=net.inject(tr,l,r,sign*float(delta[k]))
            table[2*k+int(sign>0)]=(margin(val,y)[0]-m)/delta[k]
    check(np.isfinite(table).all(),'nonfinite')
    def score(ix):
        change=table[idx,ix]*amp
        d,amb=predict(m,tie,correct,change)
        return d,amb,d.sum(1),change.sum(1)
    d,amb,c,g=score(np.arange(len(m)))
    top=pick(c,g)
    met=dict(prep=prep,main=clock()-t,suffix=int(2*np.count_nonzero(delta)),
             zero=int((d==0).sum()),tie=amb,parent_tie=int((m==0).sum()),
             count_zero=int((c==0).sum()),extrap=int((amp>delta[group,None]).sum()))
    others=[pick(c*0,g),pick(c,g*0)]
    t=clock()
    rng=np.random.default_rng(1740000+2*j)
    sh=[pick(*score(rng.permutation(len(m)))[2:]) for _ in range(1000)]
    met['shuffle1000']=clock()-t
    t=clock()
    rng=np.random.default_rng(1740001+2*j)
    un=[2*rng.choice(128,16,replace=False)+rng.integers(2,size=16) for _ in range(1000)]
    met['uniform1000']=clock()-t
    return top,others,sh,un,met,(d,g,delta,table)

def diag(net,l,x,y,edges,top,d):
    t=clock()
    full=torch.stack([audit.measured(net,[edges[i]],x,256) for i in top])
    t256=clock()-t
    t=clock()
    b=x[:64]
    actual=torch.stack([audit.measured(net,[edges[i]],b,64) for i in top])
    t64=clock()-t
    tr=net.forward(b,trace=True)
    parent=tr['logits'].argmax(1)==y[:64]
    def diff(v): return ((v.argmax(-1)==y[:64]).to(torch.int8)-parent.to(torch.int8)).numpy()
    def inject(e):
        _,v,u,s=e
        return net.inject(tr,l,v,net.scales[l]*s*tr['inputs'][l][:,u])
    inj=torch.stack([inject(edges[i]) for i in top])
    ref=diff(actual)
    est=d[top,:64]
    rr=(net.forward(x).argmax(1)==y)[:64]
    fd=((full[:,:64].argmax(-1)==y[:64]).to(torch.int8)-rr.to(torch.int8)).numpy()
    return dict(direct256=t256,direct64=t64,inject_mismatch=int((ref!=diff(inj)).sum()),
                logit_max=float((inj-actual).abs().max()),shape_mismatch=int((ref!=fd).sum()),
                mismatch=int((est!=ref).sum()),absolute=int(abs(est-ref).sum()),
                actual_changes=int((ref!=0).sum()),pred_changes=int((est!=0).sum()),
                hits=int(((ref!=0)&(est==ref)).sum())),np.stack([est,ref,diff(inj),fd])
def freeze():
    old=read(E/'freeze.json')
    for q,h in old['hashes'].items(): check(sha(E/q)==h,q)
    sub=unpack(E/'submitted.gz')
    x,y=p.inputs(sub['P'])
    choices=[]; pairs=[]; metadata=[]; preds=[]
    for j,row in enumerate(read(E/'units.json')):
        s,t,l=row['unit']
        net,_,meta=p.parent(s,t,l)
        check(meta==row['meta'],'parent')
        a,b=x[j//3],y[j//3]
        top,others,sh,un,stats,info=propose(net,l,a,b,row,j)
        ids=np.vstack([top,*others,sub['ids'][j,[4,0,1,2]],sh,un]).astype(np.uint8)
        check(ids.shape==(2007,16) and (np.diff(np.sort(ids//2,axis=1),axis=1)>0).all(),'draw')
        choices.append(ids)
        dg,pair=diag(net,l,a,b,row['edges'],top,info[0])
        check(net.digest()==meta['digest'],'rollback')
        metadata.append(dict(unit=row['unit'],**stats,**dg))
        pairs.append(pair);preds.append(info)
        print(j,round(stats['main'],5),flush=True)
    save('choices.gz',pack(ids=np.stack(choices)))
    save('pred.gz',pack(**dict(zip(['d','gain','delta','table'],map(np.stack,zip(*preds)))),p64=np.stack(pairs)))
    save('diagnostics.json',metadata)
    save('freeze.json',dict(names=names,inputs=old['hashes'],hashes={q:sha(q) for q in
         ['cpu.py','PROTOCOL.md','choices.gz','pred.gz','diagnostics.json']}))
    print('submission',sha('choices.gz'))

def gate(r):
    c=r[:,0];u=r[:,-1]
    return dict(uniform=bool(c.sum()<u.sum()),shuffle=bool(c.sum()<r[:,-2].sum()),
                fair=bool(c.sum()<=15300),later=bool(c.reshape(2,3,3)[:,1:].sum()<=u.reshape(2,3,3)[:,1:].sum()),
                seeds=bool((c.reshape(2,9).sum(1)<=u.reshape(2,9).sum(1)).all()))
def evaluate():
    for q,h in read('freeze.json')['hashes'].items(): check(sha(q)==h,q)
    ids=unpack('choices.gz')['ids']
    result=[]
    ah=read(E/'audit_sha.json')
    for j,a in enumerate(ids):
        q=E/f'a{j:02}.gz'
        check(sha(q)==ah[q.name],'audit')
        gain=unpack(q)['d'].sum(1)
        check(gain.shape==(256,),'coverage')
        result.append(gain.max()-gain[a].max(1))
    loss=np.array(result)
    np.save('loss.npy',loss)
    r=np.column_stack([loss[:,:7]*1000,loss[:,7:1007].sum(1),loss[:,1007:].sum(1)])
    check(r[:,3:7].sum(0).tolist()==[18000,17000,14000,16000],'controls')
    rules=gate(r)
    status='PASS' if all(rules.values()) else 'STOP'
    meta=read('diagnostics.json')
    with open('units.csv','w',newline='') as fp:
        w=csv.writer(fp); w.writerow(['seed','stage','layer',*names])
        for unit,vals in zip(meta,r): w.writerow([*unit['unit'],*(vals/1000)])
    lines=['# E174 CPU '+status,'','A正解数取り逃し合計。小さいほど良い。','',
           '|方式|全体|seed1|seed2|初期|中後期|層1|層7|層13|','|---|'+'---:|'*8]
    for i,name in enumerate(names):
        x=r[:,i].reshape(2,3,3)/1000
        vals=[x.sum(),*x.sum((1,2)),x[:,0].sum(),x[:,1:].sum(),*x.sum((0,1))]
        lines.append('|'+name+'|'+'|'.join(f'{v:.3f}' for v in vals)+'|')
    sums={k:sum(a[k] for a in meta) for k in meta[0] if k not in ('unit','logit_max')}
    sums['logit_max']=max(a['logit_max'] for a in meta)
    save('gate.json',dict(rules=rules,verdict=status,sums=sums))
    lines+=['',str(rules),'','E173既知の監査を再利用した探索。新規親や新規Aでの確認なし。']
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')
    print(*lines,sep='\n')
    print(sums)
if __name__=='__main__':
    try: {'freeze':freeze,'evaluate':evaluate}[mode]()
    finally:
        book[mode]=clock()-start
        save(budget,book)
        print(book)
