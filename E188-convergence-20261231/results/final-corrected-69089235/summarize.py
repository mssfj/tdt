import csv,sys,math,json,hashlib,statistics as st
from collections import Counter
from pathlib import Path
import torch,numpy as np
torch.set_num_threads(1)
p=Path('v2')
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return torch.load(f,map_location='cpu',weights_only=True)
def digest(c,s):return hashlib.sha256(c.numpy().tobytes()+s.numpy().tobytes()).hexdigest()
r=read(p/'K-N.json')
N=r['N']
shapes=[(81,90)]+[(81,81)]*14+[(10,81)]
off=np.cumsum([0]+[a*b for a,b in shapes])
train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
def verify(seed):
 d=p/f'tdt{seed}'
 b=p/f'ste/runs/E188-fixed-s{seed}'
 f=read(d/'final.json')
 curve=read(d/'curve.json')
 assert sha(d/'steps.jsonl')==f['log']
 start=load(d/'initial.pt')
 c=start['codes'].clone();s=start['scales']
 u=torch.rand(int(off[-1]),generator=torch.Generator().manual_seed(seed))
 assert torch.equal(c,(u>=2/3).to(torch.int8)-(u<1/3).to(torch.int8))
 assert torch.equal(s,torch.tensor([1/math.sqrt(b*2/3) for a,b in shapes]))
 assert digest(c,s)==read(p/'cuda.json')['initial'][str(seed)]
 best=load(d/'best.pt');end=load(d/'last.pt')
 assert all(torch.equal(v['scales'],s) for v in [best,end,load(b/'best.pt'),load(b/'last.pt')])
 assert best['freeze']==end['freeze']==sha(p/'K-N.json')
 assert f['best_i']==best['i']==min(curve,key=lambda q:q['ce'])['i']
 assert f['selected']['ce']==min(q['ce'] for q in curve)
 assert f['selected']['correct']==curve[f['best_i']//N]['correct']
 assert f['steps']==end['i']
 if not best['i']:assert torch.equal(best['codes'],c)
 for j,q in enumerate(curve):
  assert q['i']==j*N and q['best']==min(x['ce'] for x in curve[:j+1])
  if j>=50 and q['age']>=20*N:
   old=curve[j-20]['best']
   if old==0 or (old-q['best'])/old<.001:
    assert j==len(curve)-1 and f['status']=='CONVERGED' and q['elapsed']<7200
    break
 else:assert f['status']=='BUDGET'
 trans=[Counter(),Counter()];accepted=[0,0];meas=[0,0];audit=[];seen=set()
 last=[[] for _ in shapes];edit=[False]*16;age=0
 with (d/'steps.jsonl').open() as log:
  for i,line in enumerate(log):
   a=json.loads(line);l=a['l'];late=int(i>=30*N)
   if i%16==0:order=np.random.default_rng([188,seed,1,i//16]).permutation(16)
   assert a['i']==i and l==order[i%16]
   if late:edit=[True]*16
   edit[l]|=a['zero']<128 or (len(last[l])==200 and sum(last[l])>=61)
   age+=int(all(edit))
   assert a['edit']==edit[l]
   assert len(a['pick'])==min(a['physical'],r['k'])
   meas[late]+=len(a['pick'])
   w=max([(0,0.,1,None)]+[(a['count'][z],a['g'][z],-q,q) for z,q in enumerate(a['pick'])])[-1]
   assert w==a.get('win')
   last[l]=(last[l]+[int(w is None)])[-200:]
   if w is not None:
    ll,v,k,t=a['change'];idx=off[l]+v*shapes[l][1]+k
    assert ll==l and 0<=v<shapes[l][0] and 0<=k<shapes[l][1]
    assert int(c[idx])==a['old'] and t in (-1,0,1) and t!=a['old'] and (edit[l] or a['old']==0)
    c[idx]=t;trans[late][a['transition']]+=1;accepted[late]+=1
   if i+1==best['i']:assert torch.equal(best['codes'],c)
   assert ('holdout' in a)==bool(late and w is not None and i//N not in seen)
   if 'holdout' in a:
    seen.add(i//N)
    cycle,offset=divmod(256*i,len(train))
    batch=np.concatenate([np.random.default_rng([188,seed,0,k]).permutation(train) for k in (cycle,cycle+1)])[offset:offset+256]
    ids=np.random.default_rng([188,seed,3,i]).choice(np.setdiff1d(train,batch),256,replace=False)
    assert hashlib.sha256(ids.tobytes()).hexdigest()==a['holdout']['ids']
    audit.append(a['holdout'])
 assert i+1==f['steps'] and torch.equal(end['codes'],c) and digest(c,s)==end['digest'] and end['age']==age
 bp=read(b/'summary.json');assert bp['test_evaluations']==0
 low=math.inf;stale=0
 for epoch,row in enumerate(csv.DictReader((b/'metrics.csv').open()),1):
  loss=float(row['val_loss'])
  if low-loss>1e-5:low=loss;sel=epoch;stale=0
  else:stale+=1
  if epoch>=30 and stale>=20:assert epoch==bp['steps']
 assert epoch==bp['steps'] and sel==bp['best_step'] and low==bp['best_validation']['loss']
 assert sel==load(b/'best.pt')['step']
 return dict(seed=seed,tdt=f,ste=bp,ste_peak=read(b/'memory.json')['peak'],transitions=trans,accepted=accepted,measured=meas,age=age,late_audits=len(audit),late_delta={q:sum(a[q] for a in audit) for q in ['rescue','harm','ce','margin']},density=float((c!=0).double().mean()),intervals=len(curve)-1,improvement20=(curve[-21]['best']-curve[-1]['best'])/curve[-21]['best'])
n=int(sys.argv[1])
report=[verify(i) for i in range(n)]
out=dict(pairs=report)
if n==3:
 diffs=[v['tdt']['selected']['correct']/50-v['ste']['best_validation']['accuracy']*100 for v in report]
 out.update(pp=diffs,mean_pp=st.mean(diffs),se_pp=st.stdev(diffs)/math.sqrt(3))
Path('analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False))
for v in report:print(v['seed'],v['intervals'],v['tdt']['selected'],v['late_delta'],v['density'])
