"""Independent NumPy arithmetic and selector checks. No use of test or validation data."""
from core import *
from fixtures import all6,run_case,equality
from stages import safety,guard

def oracle(x,c,s):
    h=x.numpy()
    qlist=[]
    for i,shape in enumerate(ref.SHAPES):
        if i%2:
            r=h
            a=np.pad(h*h,((0,0),(0,128-h.shape[1])))
            while a.shape[1]>1:a=a[:,::2]+a[:,1::2]
            h=h/np.sqrt(a/np.float32(81)+np.float32(1e-8))
        elif i:h=np.maximum(h,0)
        scale=np.max(np.abs(h),axis=1,keepdims=True)/np.float32(127)
        scale[scale==0]=1
        q=np.clip(np.rint(h/scale),-127,127)*scale
        qlist.append(q)
        w=c[ref.OFF[i]:ref.OFF[i+1]].numpy().reshape(shape).astype('f')*s[i].item()
        h=np.zeros((len(q),len(w)),dtype='f')
        for u in range(shape[1]):h+=q[:,u,None]*w[:,u]
        if i and i%2==0:h=r+np.float32(.5)*h
    return torch.from_numpy(h),qlist

def margins(z,y):
    p=z.copy()
    idx=np.arange(len(y))
    a=p[idx,y]
    p[idx,y]=-np.inf
    return (a-p.max(1)).astype('d')

def selector(row,b,base,inputs,c,s,ids,y,l,k):
    m=margins(base.numpy(),y)
    ix=np.array(sorted(range(len(m)),key=lambda j:(abs(m[j]),ids[j]))[:64])
    assert np.array_equal(ix,b['ix'])
    tau=max(abs(m[ix]))
    edges=b['edges']
    assert len(set(e[:3] for e in edges))==len(edges)//2
    shifts=[];groups={}
    for j,(_,v,u,t) in enumerate(edges):
        old=int(c[ref.OFF[l]+v*ref.SHAPES[l][1]+u])
        assert t in (-1,0,1) and t!=old
        dz=(inputs[l][:,u]*np.float32(s[l])*np.float32(t-old)).astype('d')
        shifts.append(dz)
        groups.setdefault(v,[]).extend(abs(dz[dz!=0]))
    assert list(groups)==row['vs']
    resp=[margins(z,y[ix]) for z in b['suffix'].numpy()]
    scores=[]
    for j,(_,v,u,t) in enumerate(edges):
        g=list(groups).index(v)
        a=np.median(groups[v]) if groups[v] else 0
        assert a==row['delta'][g]
        dz=shifts[j][ix]
        q=np.where(dz>0,resp[2*g+1],resp[2*g])
        pred=m[ix]+abs(dz)*((q-m[ix])/a) if a else m[ix]
        scores.append(float((np.clip(pred,-tau,tau)-m[ix]).sum()))
    np.testing.assert_allclose(scores,b['score'][:len(edges)],atol=1e-10,rtol=0)
    order={}
    for j in sorted(range(len(edges)),key=lambda j:(-scores[j],j)):order.setdefault(edges[j][:3],j)
    assert list(order.values())==b['order'] and row['pick']==b['order'][:k]

out=Path(sys.argv[1])
safety(out)
assert read(out/'cuda.json')['pass']
im,labels,sets=data()
used={hashbuf(im[j].tobytes()) for j in sets['pilot'][:256]}
report=[]
for seed,start in [(690892350,4096),(690892351,4352)]:
    ids=sets['pilot'][start:start+256]
    images={hashbuf(im[j].tobytes()) for j in ids}
    assert len(images)==256 and used.isdisjoint(images)
    used.update(images)
    x,y=prepare(im,labels,ids)
    c,s=ref.initial(seed)
    transitions=all6(x.cuda(),'cuda',out,seed)
    assert len(transitions)==96
    for item in transitions:
        l,v,u,t=item['edge']
        edited=c.clone()
        edited[ref.OFF[l]+v*ref.SHAPES[l][1]+u]=t
        expect,_=oracle(x,edited,s)
        actual=state(seed,'cuda',edited).forward(x.cuda()).cpu()
        equality(actual,expect)
        item['max_oracle_error']=float((actual-expect).abs().max())
    print(seed,'96 full NumPy transition checks',flush=True)
    entry=dict(seed=seed,ids=ids.tolist(),transitions=transitions,cases=[])
    report.append(entry)
    buffers=[Buffers(d) for d in ('cpu','cuda')]
    for phase in range(3):
        c=ref.initial(seed)[0]
        if phase:
            z=(c==0).nonzero().flatten()[::4-phase]
            c[z]=torch.where(z%2==0,1,-1).to(torch.int8)
        base,inputs=oracle(x,c,s)
        for l in range(16):
            guard(out)
            for k in (4,8):
                a,aa=run_case(c,x,y,ids,l,phase,k,'cpu',buffers[0],seed)
                b,bb=run_case(c,x,y,ids,l,phase,k,'cuda',buffers[1],seed)
                try:
                    equality(bb['base'],base)
                    for key in ('base','suffix','measured'):equality(bb[key],aa[key])
                    for key in ('order','edges'):assert aa[key]==bb[key]
                    for key in ('pick','count','win','change'):assert a[key]==b[key]
                    assert torch.equal(aa['codes'],bb['codes'])
                    selector(b,bb,base,inputs,c,s,ids,y.numpy(),l,k)
                except Exception:
                    again=run_case(c,x,y,ids,l,phase,k,'cpu',buffers[0],seed)
                    save(out/'independent-failure.pt',(aa,bb,again))
                    raise
                entry['cases'].append([phase,l,k,b['pick'],b['win'],hashbuf(bb['codes'].numpy().tobytes())])
        print(seed,'phase',phase,flush=True)
        dump(out/'independent-progress.json',report)
    hashes=[];live=[]
    for rep in range(3):
        run=[]
        for l in range(16):
            row,dbg=run_case(c,x,y,ids,l,2,8,'cuda',buffers[1],seed)
            run.extend(hashbuf(dbg[q].numpy().tobytes()) for q in ('base','suffix','measured','codes'))
        guard(out)
        hashes.append(run);live.append(torch.cuda.memory_allocated())
    assert hashes[0]==hashes[1]==hashes[2] and max(live)-live[0]<=2**26
    entry.update(hashes=hashes,live=live)
guard(out)
dump(out/'independent.json',dict(passed=True,report=report,machine=sha(out/'machine.json')))
print('PASS independent')
