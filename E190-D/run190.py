"""Frozen E190-D entry point. No D forward before every ABC decision is on disk."""
from audit import *
from functools import lru_cache
cap=int(7200-read("prep_cost.json")["seconds"])
resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
stages=['late','29','31','old']
def gen(h,s,l,r,p):
    return np.random.default_rng([190,h,s,l,r,p])
def spec():
    plan=[]
    for h in range(4):
        for s in range(3):
            k=[[40,107,110][s],29,31,3600][h]
            random=gen(h,s,16,0,0)
            layers=[0,15]+sum([random.choice(xs,2,replace=False).tolist() for xs in [range(1,6),range(6,10),range(10,15)]],[])
            for r in range(4 if h==0 else 1):
                for j,l in enumerate(layers):
                    seed=19000000+100000*h+10000*s+100*l+r
                    plan.append(dict(stage=stages[h],s=s,k=k,l=l,j=j,r=r,seed=seed,pilot=h==0 and r==0 and j in [0,2,4,6]))
    return sorted(plan,key=lambda b:not b['pilot'])
@lru_cache(None)
def parent(s,k):
    q=read('sources.json')[f'{s}-{k}']
    assert q['archive']==sha(q['path'])
    with np.load(q['path']) as z:
        net=state(s,codes=torch.from_numpy(z['codes']))
        assert net.digest()==q['digest']
        return net,z['exp'],z['mode']
def freeze(b):
    s,k,l,r=[b[q] for q in ('s','k','l','r')]
    net,exp,modes=parent(s,k)
    edit=bool(modes[l])
    ids=gen(stages.index(b['stage']),s,l,r,1).choice(train,5632,replace=False)
    assert len(set(ids))==5632
    w=net.codes[l].numpy()
    draw=pool(w,l,edit,rng(b['seed'],2,0))
    edges=draw[1]
    old=[int(w[v,u]) for _,v,u,t in edges]
    for i,(_,v,u,t) in enumerate(edges):
        assert t!=old[i] and (edit or old[i]==0)
        assert edges[i^1][:3]==edges[i][:3] and {old[i],t,edges[i^1][3]}=={-1,0,1}
    assert len({e[:3] for e in edges})*2==len(edges)
    b.update(mode=edit,ids=ids,exposure=exp[ids],digest=net.digest(),draw=draw,old=old,
        ids_sha=hashbuf(ids.tobytes()),image_sha=hashbuf(im[ids].tobytes()))
    return b
def full(net,x,change=None):
    with temporary(net,[] if change is None else [change]):
        return torch.cat([net.forward(z) for z in x.split(256)])
def ce(z,base,y):
    return float(F.cross_entropy(z.double(),y)-F.cross_entropy(base.double(),y))
def choose_block(b):
    begin=cpu()
    s,k,l=b['s'],b['k'],b['l']
    net,_,_=parent(s,k)
    w=net.codes[l].numpy().copy()
    ids=b['ids'][:1536]
    x,y=prepare(im,labels,ids)
    draw=b['draw']
    edges=draw[1]
    old=b['old']
    clone=state(s,codes=flat(net))
    debug={}
    refrow=trial(clone,x[:256],y[:256],ids[:256],l,b['mode'],b['seed'],0,4,Buffers('cpu'),debug)
    refcpu=cpu()-begin
    tr=net.forward(x[:256],trace=True)
    pick,scores,*_=proxy(net,tr,y[:256],ids[:256],l,w,draw,Buffers('cpu'),4) if edges else ([],np.zeros(0))
    scores=scores[:len(edges)]
    assert pick==refrow['pick']
    if edges:
        assert edges==debug['edges'] and np.array_equal(scores,debug['score'][:len(edges)])
        assert torch.equal(debug['base'],tr['logits'])
    am=[metrics(full(net,x[:256],edges[q]),tr['logits'],y[:256]) for q in pick]
    assert [a['d'] for a in am]==refrow.get('count',[]) and [a['g'] for a in am]==refrow.get('g',[])
    best=max(zip(pick,am),key=lambda t:(t[1]['d'],t[1]['g'],-t[0]),default=(None,dict(d=0,g=0)))
    win=best[0] if (best[1]['d'],best[1]['g'])>(0,0) else None
    assert refrow.get('win')==win and refrow['change']==(None if win is None else edges[win])
    flip=[i for i,e in enumerate(edges) if e[-1]*old[i]==-1]
    flip.sort(key=lambda i:(-scores[i],i))
    f=flip[:4]
    z=[i^1 for i in f]
    assert all(edges[q][-1]==0 for q in z)
    birth=[i for i in rank(scores,len(edges)//2,len(edges)//2) if old[i]==0]
    groups=dict(F=f,Z=z)
    if f and len(birth)>=len(f):groups['U']=birth[:len(f)]
    t0=cpu()
    base=full(net,x[256:])
    results={}
    leaders={}
    gates={}
    for t,seq in groups.items():
        if not seq:continue
        for q in seq:
            zq=full(net,x[256:],edges[q])
            def diff(i,j):return ce(zq[i:j],base[i:j],y[256+i:256+j])
            c=diff(256,512)
            big=diff(256,1280)
            parts=[diff(i,i+64) for i in range(256,512,64)]
            results[q]=dict(B=diff(0,256),C=c,C1024=big,parts=parts,
                gates=[c<0,big<0,c<0 and sum(p<0 for p in parts)>=3])
        leaders[t]=min(seq,key=lambda q:(results[q]['B'],q))
        gates[t]=results[leaders[t]]['gates']
    assert net.digest()==b['digest']
    return dict(n=len(f),supply=[len(flip),len(flip),len(birth)],groups=groups,scores=scores,
        R0=refrow,r0pick=best[0],ABC=results,leaders=leaders,gates=gates,refcpu=refcpu,
        bc_cpu=cpu()-t0,abc_cpu=cpu()-begin,abc_full=2*(1+len(pick))+5*(1+len(results)))
def sealed(b,d):
    start=cpu()
    net,_,_=parent(b['s'],b['k'])
    ids=b['ids'][1536:]
    x,y=prepare(im,labels,ids)
    base=full(net,x)
    qs=set(d['ABC'])
    if d['r0pick']!=None:qs.add(d['r0pick'])
    result={}
    for q in sorted(qs):
        z=full(net,x,b['draw'][1][q])
        result[q]=metrics(z,base,y)
    assert net.digest()==b['digest']
    return dict(metrics=result,seconds=cpu()-start,full=16*(1+len(qs)),label_sha=hashbuf(labels[ids].tobytes()))
def budget(fixed,unit):
    if fixed+168*unit<=7200:return 168
    if fixed+96*unit<=7200:return 96
    if fixed+48*unit<=7200:return 48
    return 0
def main():
    plan=[freeze(b) for b in spec()]
    write('design',dict(stages=stages,layers='[190,h,s,16,0,0]',ids='[190,h,s,l,r,1]',
        pool='[188,19000000+100000*h+10000*s+100*l+r,2,0]',pilot='late r0 j=0,2,4,6',blocks=plan))
    design=sha('design.json')
    print('frozen',design,cpu(),flush=True)
    decisions=[choose_block(b) for b in plan]
    write('decisions',decisions)
    lock=sha('decisions.json')
    assert all(b['pilot']==(i<12) for i,b in enumerate(plan))
    fixed=cpu()+read('prep_cost.json')['seconds']
    print('ABC locked',lock,fixed,flush=True)
    D={}
    for i in range(12):D[i]=sealed(plan[i],decisions[i])
    unit=sum(d['seconds'] for d in D.values())/12
    count=budget(fixed,unit)
    write('budget',dict(fixed=fixed,unit=unit,forecast=fixed+168*unit,count=count,design=design,decisions=lock))
    print('cost only',unit,count,flush=True)
    assert count,'INCONCLUSIVE'
    for i,b in enumerate(plan):
        if i<12 or (count<168 and b['stage']!='late') or (count==48 and b['r']>=2):continue
        D[i]=sealed(b,decisions[i])
        if len(D)%24==0:print('progress',len(D),cpu(),flush=True)
    assert len(D)==count and sha('design.json')==design and sha('decisions.json')==lock
    write('sealed',D)
    total=cpu()+read('prep_cost.json')['seconds']
    write('cost',dict(cpu=total,core_hours=total/3600,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        abc=sum(d['abc_full'] for d in decisions),D=sum(d['full'] for d in D.values()),suffix=sum(2*bool(b['draw'][1]) for b in plan),
        refcpu=sum(d['refcpu'] for d in decisions),bc_cpu=sum(d['bc_cpu'] for d in decisions),D_cpu=sum(d['seconds'] for d in D.values())))
if __name__=='__main__':main()

