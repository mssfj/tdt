from model import *
# Ordered (control, treatment). Audit windows use the same train-only streams.
FACTORS=[
 ('range','subset','all'),
 ('rank','response','factor'),
 ('width','best','nested'),
 ('equal_calls','singles','nested'),
 ('memory','current','carry'),
 ('direction','adjacent','direct'),
 ('adopt','class','ce'),
 ('guard','none','guard')]
def spec(name,side):
    return next(pair[1+side] for pair in FACTORS if pair[0]==name)
def select(evidence):
    choices=[];details=[]
    for j,(name,*_) in enumerate(FACTORS):
        v=[]
        for seed in SEEDS:
            group=[r for r in evidence if r['seed']==seed and r['factor']==name]
            assert len(group)==(8 if name=='memory' else 16)
            v.append(float(np.mean([r['arms'][1]['gain_s']-r['arms'][0]['gain_s'] for r in group])))
        mean=float(np.mean(v));assert math.isfinite(mean)
        yes=sum(a>0 for a in v)>=2 and mean>0
        if yes:choices.append((mean,-j,name))
        details.append(dict(factor=name,values=v,mean=mean,eligible=yes))
    return dict(winner=max(choices)[2] if choices else None,details=details)
def state_from(parent,seed,ids,d):
    if 'mem' in parent:return Historical(seed,ids,d,parent)
    # No historical state in S.
    return Historical(seed,ids,d,dict(codes=parent['codes'],scale=parent['scale'],mem={},stage=1,i=parent['meta']['i']))
def mechanism(m,data,l,token,name,side,qa=None,apply=False):
    start=timed(m.d)
    kind=spec(name,side)
    gen=np.random.default_rng(token)
    ids=triple(m.ids,256,gen)
    (x,y),sel,guard=[get(data,t) for t in ids]
    s,c=m.s,m.c
    base=local(c,l)
    ij=None
    if name=='rank':
        # Eight receivers; E193 pool returns two legal directions per edge.
        w=base.view(ref.SHAPES[l]).cpu().numpy()
        draw=pool(w,l,True,gen)
        edges=draw[1]
        assert len(edges)==256
        coords=np.array([v*w.shape[1]+u for _,v,u,_ in edges[::2]])
        # Same adjacent target, uniform tie at zero, independent of rank.
        current=w.ravel()[coords]
        dst=np.where(current==0,gen.choice([-1,1],128),0)
        if kind=='factor':
            g=sensitivity(c,s,l,x,y,.05).cpu().numpy()
            merit=-g[coords]*(dst-current)
        else:
            net=state(m.seed,m.d,c)
            tr=net.forward(x,True)
            _,scores,*_=proxy(net,tr,y,ids[0],l,w,draw,Buffers(m.d),4)
            merit=scores[2*np.arange(128)+(np.array([e[-1] for e in edges[::2]])!=dst)]
        order=np.argsort(-merit,kind='stable')[:32]
        ix=torch.tensor(coords[order],device=m.d);t=torch.tensor(dst[order],device=m.d,dtype=torch.int8)
        ij=h(np.stack([coords,dst]))
    else:
        g=sensitivity(c,s,l,x,y,.05)
        if not torch.isfinite(g).all():raise ArithmeticError()
        if kind=='carry':
            assert l in m.mem and m.mem[l][2]>0
            g=ema(m.mem,l,g)
        if name=='range':
            sample=np.sort(gen.choice(len(base),128,replace=False))
            ij=h(sample)
        idx=torch.tensor(sample,device=m.d) if kind=='subset' else None
        ix,t=ranked(base,g,idx,kind=='direct')
    shape=kind if kind in ('best','singles') else 'nested'
    rows=proposals(base,ix,t,shape)
    rule=kind if kind in ('none','class') else 'guard'
    q,ok,losses,ev=choose_rows(c,s,l,rows,sel,guard,rule)
    diff=delta(base,rows[q])
    if ok and apply:base.copy_(rows[q])
    if ok and not apply:
        shadow=base.clone()
        shadow.copy_(rows[q])
    duration=timed(m.d)-start
    result=dict(l=l,kind=kind,ids=h(np.concatenate(ids)),pool=ij,ix=ix.tolist(),targets=t.tolist(),changes=diff,q=q,losses=losses,ev=ev,accept=ok,seconds=duration)
    if qa is not None:
        assert not apply
        u,v=qa
        vals=[objective(logits(c,s,l,a,u),v) for a in rows]
        gains=[vals[0]-a for a in vals]
        chosen=gains[q];gain=chosen if ok else 0.
        result.update(oracle=max(gains),selected=chosen,accepted=gain,gain_s=gain/duration,improved=int(gain>0),ce=vals,audit_seconds=timed(m.d)-start-duration)
    return result
def audit_unit(parent,seed,typ,at,l,data,ids,d,qa):
    rows=[]
    for j,(name,*_) in enumerate(FACTORS):
        if name=='memory' and typ=='S':continue
        token=[194,1,seed,at,l]
        arms=[None,None]
        for k in ([1,0] if (seed+l+j+at)%2 else [0,1]):
            m=state_from(parent,seed,ids,d)
            arms[k]=mechanism(m,data,l,token,name,k,qa)
        left,right=arms
        assert left['ids']==right['ids'] and left['pool']==right['pool']
        if name in ('width','equal_calls','adopt','guard'):assert left['ix']==right['ix'] and left['targets']==right['targets']
        if name in ('adopt','guard'):assert left['q']==right['q'] and left['losses']==right['losses']
        rows.append(dict(seed=seed,parent=typ,at=at,l=l,factor=name,arms=arms))
    return rows
