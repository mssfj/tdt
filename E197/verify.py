import numpy as np,math,csv,json,resource,time
from pathlib import Path
def rows(f):return list(csv.DictReader(open(f)))
def equal(a,b):
    global error
    e=np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)))
    assert e<1e-10,e
    error=max(error,e)
def predict(x,w):
    a,b,c=np.array(w,dtype=np.int64)
    for m in (a,b):x=np.minimum(127,np.maximum(0,np.rint(np.einsum('ni,ji->nj',x,m)/2)))
    return np.einsum('ni,ji->nj',x,c)/2
def logp(x,w):
    z=predict(x,w)/4
    return z-np.logaddexp.reduce(z,axis=1)[:,None]
error=0
arms='P M I Iextra N F'.split()
table=rows('seeds.csv');result=rows('arms.csv');original=rows('reproduction.csv')
states=np.load('states.npy')
assert len(table)==32 and len(result)==192 and len(original)==384
emb=np.random.Generator(np.random.PCG64(19616)).integers(-4,5,(8,4))
X=np.array([np.r_[a,b] for a in emb for b in emb])
for l,s in enumerate(range(196100,196132)):
    for t in [0,1]:
        root=f'src/confirm/{t}-{s}'
        q=np.load(root+'.Q.npz')
        f=np.load(root+'.npz')
        w={a:r['weights'] for a in arms for r in [json.load(open(root+'.json'))['arms']['time_'+a]]}
        for a in arms:
            v=-logp(q['x'],w[a])[np.arange(1024),q['y']].mean() if t else np.square(predict(q['x'],w[a])-q['y']).mean()
            row=next(r for r in original if int(r['task'])==t and int(r['seed'])==s and r['arm']==a)
            equal(v,row['old'])
            if t:equal(v,next(r['hard'] for r in result if r['arm']==a and int(r['seed'])==s))
    p=np.exp(logp(X,f['teacher']))
    W=np.zeros((64,64))
    for i in range(64):W[i,i%8*8:i%8*8+8]=p[i]
    pos=np.stack([np.linalg.matrix_power(W,k).mean(0) for k in range(16)])
    equal(states[l],np.column_stack([pos.T,p]))
    joint=pos.mean(0)[:,None]*p
    marginal=joint.sum(0)
    H=-sum(v*math.log(v) for v in marginal)
    J=np.sum(joint*np.log(p/marginal))
    star=H-J
    L={a:-np.sum(joint*logp(X,w[a])) for a in arms}
    F=L['F']
    assert int(table[l]['seed'])==s
    equal([table[l][k] for k in ['H','J','Lstar','F','Fexcess','A','B1','B2','reference']],[H,J,star,F,F-star,.99*F-star,F-star-.02,J-.10,J-.01*H])
    for a,z in L.items():
        r=next(r for r in result if r['arm']==a and int(r['seed'])==s)
        equal([r[k] for k in ['L','excess','ratioF','deltaF','recovery','hardMinusSoft']],[z,z-star,z/F,z-F,1-(z-star)/J,float(r['hard'])-z])
idx=np.random.Generator(np.random.PCG64(19701)).choice(32,(100000,32))
bounds={}
for r in rows('intervals.csv'):
    a,k=r['arm'],r['metric']
    v=np.array([float(row[k]) for row in (table if a=='teacher' else result) if row.get('arm',a)==a])
    assert len(v)==int(r['n'])==32
    b=np.sort(v[idx].sum(1)/32)
    equal([r['mean'],r['lo'],r['hi']],[math.fsum(v)/32,b[2499]*.025+b[2500]*.975,b[97499]*.975+b[97500]*.025])
    if k in ['A','B1','B2']:bounds[k]=(b[2499]*.025+b[2500]*.975,b[97499]*.975+b[97500]*.025)
print('PASS independent hard labels, transition matrix powers, direct MI, soft metrics and intervals',len(bounds),'gates, max abs discrepancy',error)
print('STOP' if min(h for _,h in bounds.values())<0 else 'CONSIDER' if min(l for l,_ in bounds.values())>0 else 'INCONCLUSIVE')
print(time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
