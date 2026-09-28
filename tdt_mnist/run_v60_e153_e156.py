"""Preregistered sequential suite: candidate generation, sensitivity, plateaus, transfer."""
import ast, hashlib, json, os, shutil, time, traceback, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST
from experiment_v59 import HERE, OFF, SHAPES, setup, datasets, initial, matrices, norm, quant, dump, checkpoint
from forward_coordinate_engine_v2 import model_forward, model_trace, stable_suffix, activate, KS
from moment_vector_engine import MomentVectorEngine
from diagnose_v60_e127 import Evaluator, stats
from diagnose_v60_e150 import order_edges, reference_edges, cpu_moment, measure
from diagnose_v60_e151 import pool_edges, cpu_preflight
from train_v60_e152 import sample, put, state
ROOT=HERE/'results/e153-e156-v60-20260926-r1'
STAGES=['early','middle','late']; FIXED=[16,32,96,192]

def read(p): return json.loads(p.read_text())
def load(p): return torch.load(p,map_location='cpu',weights_only=False)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def codekey(c): return hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest()
def progress(**v): dump(ROOT/'RUNNING.json',dict(pid=os.getpid(),**v))
class KindEvaluator(Evaluator):
 def __init__(self,batch,kind): self.kind=kind; super().__init__(batch)
 def run(self):
  logits=model_forward(self.x,matrices(self.c,self.s),self.kind)
  return F.cross_entropy(logits,self.y,reduction='none'),logits.argmax(-1)
 def full(self,c,s,x,y):
  # All datasets/samples use divisible chunks except train tail. Tail must use same activation.
  self.c.copy_(c); self.s.copy_(s); ls=[]; ps=[]
  for start in range(0,len(x),self.batch):
   xx,yy=x[start:start+self.batch],y[start:start+self.batch]
   if len(xx)==self.batch:
    self.x.copy_(xx); self.y.copy_(yy); self.graph.replay()
    if start==0:
     a,b=self.run(); assert torch.equal(a,self.loss) and torch.equal(b,self.pred)
    a,b=self.loss,self.pred
   else:
    logits=model_forward(xx,matrices(c,s),self.kind); a=F.cross_entropy(logits,yy,reduction='none'); b=logits.argmax(-1)
   ls.append(a.cpu().numpy().copy()); ps.append(b.cpu().numpy().astype(np.uint8))
  return np.concatenate(ls),np.concatenate(ps)

def freeze():
 ROOT.mkdir(exist_ok=False); (ROOT/'sources').mkdir(); (ROOT/'inputs').mkdir(); todo=[Path(__file__).stem]; seen=set()
 while todo:
  n=todo.pop()
  if n in seen: continue
  seen.add(n); p=HERE/(n+'.py'); shutil.copy2(p,ROOT/'sources'/p.name)
  for node in ast.walk(ast.parse(p.read_text())):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists(): todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E153_E156_OPEN_QUESTIONS_PROTOCOL.md',ROOT/'sources'); old=HERE/'results/e150-v60-20260926'; manifest=read(old/'archive_manifest.json'); refs={}
 assert read(old/'INTEGRITY_AUDIT.json')['passed']
 for seed in range(3):
  for stage in STAGES:
   paths=[old/'inputs'/f's{seed}-{stage}.pt']
   for layer in [0,3,8,15]: paths.extend((old/'units'/f's{seed}-{stage}-l{layer:02d}').glob('*'))
   for p in paths:
    if not p.is_file(): continue
    rel=p.relative_to(old); assert sha(p)==manifest[str(p.relative_to(HERE.parent))]; dst=ROOT/'inputs'/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dst); refs[str(rel)]=dict(path=str(p),sha256=sha(p))
 dump(ROOT/'input_hashes.json',refs); dump(ROOT/'source_hashes.json',{p.name:sha(p) for p in (ROOT/'sources').iterdir()}); dump(ROOT/'CPU_PREFLIGHT.json',cpu_preflight())
 configs=[]
 def add(experiment,seed,stage,generator,guard,seconds,task='mnist_old',kind='relu'):
  configs.append(dict(experiment=experiment,seed=seed,stage=stage,generator=generator,guard=guard,seconds=seconds,task=task,kind=kind,id=f'{task}-{kind}-s{seed}-{stage}-{generator}-{guard}'))
 for stage in STAGES:
  for seed in range(3):
   gs=['nested','pair_original','pair_rms','pair_raw','pair_accuracy']; shift=(seed+STAGES.index(stage))%len(gs)
   for g in gs[shift:]+gs[:shift]: add('E153',seed,stage,g,'strict',180)
 for stage in STAGES:
  for seed in range(3):
   guards=['strict','tie_ce','tie_coin']; shift=(seed+STAGES.index(stage))%3
   for guard in guards[shift:]+guards[:shift]: add('E155',seed,stage,'nested',guard,120)
 for task in ['mnist_fresh','synthetic']:
  for kind in ['relu','leaky01']:
   for seed in [3,4,5]:
    conditions=[('nested','strict'),('nested','tie_ce'),('pair_rms','strict'),('pair_rms','tie_ce')]; shift=(seed+['relu','leaky01'].index(kind))%4
    for g,guard in conditions[shift:]+conditions[:shift]: add('E156',seed,'fresh',g,guard,120,task,kind)
 dump(ROOT/'QUEUE.json',dict(training_runs=configs,diagnostic='E154:36 states/144 pairs',order=['E154','E153','E155','E156'])); return configs

def getdata(task):
 if task=='mnist_old': return datasets()[:2]
 p=ROOT/f'{task}-data.pt'
 if p.exists():
  a=load(p); return [(a[n+'x'].cuda(),a[n+'y'].cuda()) for n in ['train','validation']]
 if task=='mnist_fresh':
  raw=MNIST(HERE/'data',train=True,download=False); ids=torch.randperm(60000,generator=torch.Generator().manual_seed(1565900)); x=F.adaptive_avg_pool2d(raw.data.float().unsqueeze(1)/255,(9,10)); x=((x-.1307)/.3081).flatten(1); y=raw.targets
 else:
  rng=np.random.default_rng(1561000); x=torch.from_numpy(rng.standard_normal((60000,90)).astype(np.float32)); y=(x[:,:10]+.75*x[:,10:20]*x[:,20:30]+.25*x[:,30:40]).argmax(1); ids=torch.from_numpy(rng.permutation(60000))
 a={}
 for n,ix in [('train',ids[5000:55000]),('validation',ids[:5000]),('untouched',ids[55000:])]: a[n+'x']=x[ix]; a[n+'y']=y[ix]; a[n+'ids']=ix
 torch.save(a,p); dump(ROOT/f'{task}-data-hash.json',dict(sha256=sha(p),train=50000,validation=5000,untouched=5000)); return [(a[n+'x'].cuda(),a[n+'y'].cuda()) for n in ['train','validation']]

def parent(cfg):
 if cfg['stage']!='fresh': return load(ROOT/'inputs/inputs'/f"s{cfg['seed']}-{cfg['stage']}.pt")
 c,s=initial(cfg['seed']); return dict(codes=c,scales=s,evidence=[dict(first=torch.zeros(int(OFF[l+1]-OFF[l])),second=torch.zeros(int(OFF[l+1]-OFF[l])),t=0) for l in range(16)])
def vstats(ev,c,s,data): return stats(*ev.full(c,s,*data[1]),data[1][1].cpu().numpy())
def nested(base,q):
 order=reference_edges(base,q); zs=[]
 for k in KS[1:]:
  z=base.copy()
  for i,d in order[:k]:
   if float(q[i])*d<0: z[i]+=d
  zs.append(z)
 return zs

def choose_targets(base,qp,qo,qc,gc,generator,rank):
 if generator=='nested': return nested(base,qp),None,None
 a=order_edges(base,qp)[rank]; p=pool_edges(base,qo,qo if generator=='pair_original' else qc,a); zs=[]
 for i,d in p:
  z=base.copy(); z[a[0]]+=a[1]; z[i]+=d; zs.append(z)
 return zs,a,p

def accepts(guard,errors,ce,coin,revisited,changed):
 return bool(changed and not revisited and (errors[1]<errors[0] or (errors[1]==errors[0] and ((guard=='tie_ce' and ce[1]<ce[0]-1e-7) or (guard=='tie_coin' and coin<.25)))))

def data_rng(cfg): return np.random.default_rng(1535000+100*cfg['seed']+(['early','middle','late','fresh'].index(cfg['stage']))+10000*['mnist_old','mnist_fresh','synthetic'].index(cfg['task']))

@torch.no_grad()
def train(cfg,cp,es,ev,data):
 out=ROOT/cfg['experiment']/'runs'/cfg['id']; out.mkdir(parents=True); (out/'attempts').mkdir(); dump(out/'config.json',cfg); prep=time.perf_counter(); c,s=cp['codes'].cuda(),cp['scales'].cuda(); x,y=data[0]; labels=y.cpu().numpy(); rng=data_rng(cfg)
 for e,v in zip(es,cp['evidence']): put(e,v)
 v=vstats(ev,c,s,data); pv=v.copy()
 if 'validation' in cp: assert v['accuracy']==cp['validation']['accuracy'] and abs(v['loss']-cp['validation']['loss'])<1e-6
 step=accepted=tie_accepted=examples=0; best=v['loss']; visited={codekey(c)}; metrics=[]; extra_r=0.
 def save(name,seconds): checkpoint(out/name,c,s,cfg,step,validation=v,seconds=seconds,evidence=[e.state_dict() for e in es],data_rng=rng.bit_generator.state)
 save('initial.pt',0); save('best_ce.pt',0); prep=time.perf_counter()-prep; start=time.perf_counter(); last_eval=0.
 def record():
  nonlocal v,best,last_eval
  v=vstats(ev,c,s,data)
  if v['loss']<best-1e-7: best=v['loss']; save('best_ce.pt',time.perf_counter()-start)
  if step in FIXED: save(f'step{step}.pt',time.perf_counter()-start)
  save('latest.pt',time.perf_counter()-start); last_eval=time.perf_counter()-start; metrics.append(dict(step=step,seconds=last_eval,validation=v)); dump(out/'metrics.json',metrics)
 while True:
  step+=1; l=(step-1)%16; rank=((step-1)//16)%6; lo,hi=OFF[l:l+2]; base=c[lo:hi].cpu().numpy().copy(); e=es[l]; pi,ri,si=rng.choice(len(x),24576,replace=False).reshape(3,8192); coin=float(rng.random()); gp,qp,common=sample(e,c,s,x[pi],y[pi],state(e)); arrays=dict(P=pi,R=ri,S=si,gp=gp,qp=qp); go=qo=gc=qc=None
  if cfg['generator']!='nested':
   a=order_edges(base,qp)[rank]; ca=c.clone(); ca[int(lo)+a[0]]+=a[1]; go,qo,_=sample(e,c,s,x[ri],y[ri],common); gc,qc,_=sample(e,c if cfg['generator']=='pair_original' else ca,s,x[ri],y[ri],common); put(e,common); arrays.update(go=go,qo=qo,gc=gc,qc=qc)
  zs,a,p=choose_targets(base,qp,qo,qc,gc,cfg['generator'],rank); targets=[]
  for z in zs:
   cc=c.clone(); cc[lo:hi]=torch.from_numpy(z).cuda(); targets.append(cc)
  selection_start=time.perf_counter()
  if cfg['generator'] in ['nested','pair_accuracy']:
   ids=si if cfg['generator']=='nested' else ri; costs=[]
   for j,cc in enumerate(targets):
    _,pr=ev.full(cc,s,x[ids],y[ids]); arrays[f'select{j}']=pr; costs.append(int((pr!=labels[ids]).sum())); examples+=len(ids)
   if cfg['generator']=='pair_accuracy': extra_r+=time.perf_counter()-selection_start
  else:
   qq=qo if cfg['generator']=='pair_original' else gc if cfg['generator']=='pair_raw' else qc; costs=[float(qq[i])*d for i,d in p]
  j=min(range(len(targets)),key=lambda k:costs[k]); cc=targets[j]; changed=bool(torch.any(c!=cc)); losses=[]; errors=[]
  for z,name in [(c,'before'),(cc,'after')]:
   ls,pr=ev.full(z,s,x,y); arrays[name+'_pred']=pr; arrays[name+'_loss']=ls; losses.append(float(ls.astype(float).mean())); errors.append(int((pr!=labels).sum())); examples+=len(x)
  ident=codekey(cc); revisit=ident in visited; take=accepts(cfg['guard'],errors,losses,coin,revisit,changed); record_step=dict(step=step,layer=l,rank=rank,A=a,pool=p,selected=j,costs=costs,guard_errors=errors,guard_ce=losses,coin=coin,revisited=revisit,changed=changed,accepted=take,WC=int(((arrays['before_pred']!=labels)&(arrays['after_pred']==labels)).sum()),CW=int(((arrays['before_pred']==labels)&(arrays['after_pred']!=labels)).sum()))
  np.savez_compressed(out/'attempts'/f'{step:05d}.npz',**arrays)
  with (out/'steps.jsonl').open('a') as f: f.write(json.dumps(record_step)+'\n')
  if take: c=cc; visited.add(ident); accepted+=1; tie_accepted+=int(errors[1]==errors[0])
  torch.cuda.synchronize(); elapsed=time.perf_counter()-start
  if step%16==0 or elapsed-last_eval>=30 or elapsed>=cfg['seconds']: record()
  progress(experiment=cfg['experiment'],status='training',run=cfg['id'],step=step,accepted=accepted,seconds=time.perf_counter()-start)
  if time.perf_counter()-start>=cfg['seconds']:
   if not metrics or metrics[-1]['step']!=step: record()
   break
 save('last.pt',time.perf_counter()-start); row=dict(**cfg,steps=step,accepted=accepted,tie_accepted=tie_accepted,scoring_examples=examples,extra_r_seconds=extra_r,loop_seconds=time.perf_counter()-start,preparation_seconds=prep,parent_validation=pv,final_validation=v,best_validation=load(out/'best_ce.pt')['validation'],coverage96=step>=96)
 dump(out/'summary.json',row); print(cfg['experiment'],'TRAIN',cfg['id'],step,accepted,v['accuracy'],flush=True); return out

@torch.no_grad()
def audit_run(out,cp,ev,alt,data):
 start=time.perf_counter(); cfg=read(out/'config.json'); row=read(out/'summary.json'); c=cp['codes'].clone(); s=cp['scales']; evidence=[dict(first=v['first'].numpy().copy(),second=v['second'].numpy().copy(),t=v['t']) for v in cp['evidence']]; cps={p.stem:load(p) for p in out.glob('*.pt')}; rng=data_rng(cfg); visited={codekey(c)}; labels=data[0][1].cpu().numpy(); records=[json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()]
 def check(step):
  for saved in cps.values():
   if saved['step']!=step: continue
   assert torch.equal(c,saved['codes']) and torch.equal(s,saved['scales']) and saved['data_rng']==rng.bit_generator.state
   for a,b in zip(evidence,saved['evidence']): assert a['t']==b['t'] and np.allclose(a['first'],b['first'].numpy(),atol=1e-9,rtol=1e-5) and np.allclose(a['second'],b['second'].numpy(),atol=1e-10,rtol=1e-5)
 check(0)
 for step,r in enumerate(records,1):
  l=(step-1)%16; lo,hi=OFF[l:l+2]; assert r['step']==step and r['layer']==l and r['rank']==((step-1)//16)%6
  with np.load(out/'attempts'/f'{step:05d}.npz') as z:
   pi,ri,si=rng.choice(len(labels),24576,replace=False).reshape(3,8192); coin=float(rng.random()); assert r['coin']==coin and np.array_equal(pi,z['P']) and np.array_equal(ri,z['R']) and np.array_equal(si,z['S']); evidence[l],qp=cpu_moment(evidence[l],z['gp']); assert np.allclose(qp,z['qp'],atol=1e-5,rtol=1e-4)
   if cfg['generator']!='nested':
    for g,q in [('go','qo'),('gc','qc')]:
     _,qq=cpu_moment(evidence[l],z[g]); assert np.allclose(qq,z[q],atol=1e-5,rtol=1e-4)
    if cfg['generator']=='pair_original': assert np.array_equal(z['go'],z['gc']) and np.array_equal(z['qo'],z['qc'])
   base=c[lo:hi].numpy(); zs,a,p=choose_targets(base,z['qp'],z['qo'] if 'qo' in z else None,z['qc'] if 'qc' in z else None,z['gc'] if 'gc' in z else None,cfg['generator'],r['rank']); assert (None if a is None else list(a))==r['A'] and (None if p is None else [list(v) for v in p])==r['pool']
   if a is not None: assert a==reference_edges(base,z['qp'])[r['rank']] and p==pool_edges(base,z['qo'],z['qo'] if cfg['generator']=='pair_original' else z['qc'],a,True)
   if cfg['generator'] in ['nested','pair_accuracy']:
    ids=si if cfg['generator']=='nested' else ri; costs=[]
    for j,zz in enumerate(zs):
     pred=z[f'select{j}']; costs.append(int((pred!=labels[ids]).sum()))
     if step==1:
      cc=c.clone(); cc[lo:hi]=torch.from_numpy(zz); _,actual=ev.full(cc.cuda(),s.cuda(),data[0][0][ids],data[0][1][ids]); assert np.array_equal(actual,pred)
   else:
    qq=z['qo' if cfg['generator']=='pair_original' else 'gc' if cfg['generator']=='pair_raw' else 'qc']; costs=[float(qq[i])*d for i,d in p]
   assert costs==r['costs']; j=min(range(len(zs)),key=lambda k:costs[k]); assert j==r['selected']; cc=c.clone(); cc[lo:hi]=torch.from_numpy(zs[j]); assert bool((cc.abs()<=1).all()) and bool(((cc.to(torch.int16)-c).abs()<=1).all()); errors=[]; losses=[]
   for target,name in [(c,'before'),(cc,'after')]:
    ls,pr=ev.full(target.cuda(),s.cuda(),*data[0]); assert np.array_equal(pr,z[name+'_pred']) and np.array_equal(ls,z[name+'_loss']); errors.append(int((pr!=labels).sum())); losses.append(float(ls.astype(float).mean()))
   assert errors==r['guard_errors'] and losses==r['guard_ce']; assert r['WC']==int(((z['before_pred']!=labels)&(z['after_pred']==labels)).sum()) and r['CW']==int(((z['before_pred']==labels)&(z['after_pred']!=labels)).sum()); assert r['WC']-r['CW']==errors[0]-errors[1]
   ident=codekey(cc); assert r['revisited']==(ident in visited) and r['changed']==bool(torch.any(c!=cc)); take=accepts(cfg['guard'],errors,losses,coin,ident in visited,r['changed']); assert take==r['accepted']
   if take: c=cc; visited.add(ident)
  check(step)
 assert len(records)==row['steps'] and sum(r['accepted'] for r in records)==row['accepted'] and row['loop_seconds']>=cfg['seconds']; assert sum(r['accepted'] and r['guard_errors'][0]==r['guard_errors'][1] for r in records)==row['tie_accepted']
 assert vstats(ev,c.cuda(),s.cuda(),data)==row['final_validation']; row['alternate_validation']=vstats(alt,c.cuda(),s.cuda(),data); row['alternate_parent_validation']=vstats(alt,cp['codes'].cuda(),s.cuda(),data); row['fixed_steps']={}
 for step in FIXED:
  if f'step{step}' in cps:
   cpstep=cps[f'step{step}']; vv=vstats(ev,cpstep['codes'].cuda(),s.cuda(),data); assert vv==cpstep['validation']; row['fixed_steps'][str(step)]=dict(primary=vv,alternate=vstats(alt,cpstep['codes'].cuda(),s.cuda(),data),seconds=cpstep['seconds'])
 dump(out/'summary.json',row); dump(out/'AUDIT.json',dict(passed=True,checkpoint_replay=True,all_guard_predictions_and_losses_recomputed=True,all_selection_saved_predictions_reduced=True,first_selection_recomputed=True,seconds=time.perf_counter()-start)); print(cfg['experiment'],'AUDIT',cfg['id'],flush=True); return row

def ordinary_suffix(output,layer,t,mats,kind='relu',quantized=True):
 if layer==15: return output
 def lin(z,i): return F.linear(quant(z) if quantized else z,mats[i])
 if layer==0: h=output; start=0
 elif layer%2:
  b=(layer-1)//2; h=t['residuals'][b]+.5*lin(activate(output,kind),layer+1); start=b+1
 else:
  b=(layer-2)//2; h=t['residuals'][b]+.5*output; start=b+1
 for b in range(start,7): h=h+.5*lin(activate(lin(norm(h),1+2*b),kind),2+2*b)
 return lin(norm(h),15)

@torch.no_grad()
def diagnostic(data):
 root=ROOT/'E154'; root.mkdir(); rows=[]; started=time.perf_counter(); x,y=data[0]; ts=[-.1,-.01,-.001,0.,.001,.01,.1,.5,1.]; units=0
 for seed in range(3):
  for stage in STAGES:
   cp=load(ROOT/'inputs/inputs'/f's{seed}-{stage}.pt'); s=cp['scales'].cuda()
   for l in [0,3,8,15]:
    unit=f's{seed}-{stage}-l{l:02d}'; inp=ROOT/'inputs/units'/unit; info=read(inp/'result.json'); a=tuple(info['anchors'][0]); c=cp['codes'].cuda(); lo,hi=OFF[l:l+2]; base=c[lo:hi].cpu().numpy(); ca=c.clone(); ca[int(lo)+a[0]]+=a[1]
    with np.load(inp/'measurements.npz') as z,np.load(inp/'batches.npz') as batches:
     g=z['conditional_0_g']; qc=z['conditional_0_q']; qo=z['original_rerun_0_q']; pool=pool_edges(base,qo,qc,a); ri=batches['R'][0]; yy=y[ri]; xx=x[ri]; m=z['conditional_0_m']/(1-.9**int(z['conditional_0_t'])); vv=cp['evidence'][l]; st=dict(first=vv['first'].numpy(),second=vv['second'].numpy(),t=vv['t']); st,_=cpu_moment(st,z['g_P']); branch,qq=cpu_moment(st,g); assert np.allclose(qq,qc,atol=1e-5,rtol=1e-4) and branch['t']==int(z['conditional_0_t'])
    mats=matrices(ca,s); trace=model_trace(xx,mats); z0=trace['outputs'][l]; full0=model_forward(xx,mats); assert torch.equal(full0,trace['logits']); perunit=[]
    for slot,(i,d) in enumerate(pool):
     cc=ca.clone(); cc[int(lo)+i]+=d; tr1=model_trace(xx,matrices(cc,s)); z1=tr1['outputs'][l]; full1=model_forward(xx,matrices(cc,s)); assert torch.equal(full1,tr1['logits']); arrays=dict(R=ri,labels=yy.cpu().numpy(),codes_A=ca.cpu().numpy(),codes_AB=cc.cpu().numpy()); curves={}
     for name in ['ordinary','stable','no_downstream_quant']:
      losses=[]; errors=[]
      for ti,t in enumerate(ts):
       zz=z0 if t==0 else z1 if t==1 else z0+t*(z1-z0)
       logits=stable_suffix(zz,l,trace,mats,'relu',ca,s) if name=='stable' else ordinary_suffix(zz,l,trace,mats,quantized=name=='ordinary')
       if name=='ordinary' and t in [0,1]: assert torch.equal(logits,full0 if t==0 else full1)
       loss=F.cross_entropy(logits,yy,reduction='none').cpu().numpy(); pred=logits.argmax(-1).cpu().numpy().astype(np.uint8); arrays[f'{name}_loss{ti}']=loss; arrays[f'{name}_pred{ti}']=pred; losses.append(float(loss.astype(float).mean())); errors.append(int((pred!=yy.cpu().numpy()).sum()))
      slopes={str(h):(losses[ts.index(h)]-losses[ts.index(-h)])/(2*h) for h in [.001,.01,.1]}; curves[name]=dict(losses=losses,errors=errors,slopes=slopes,finite_ce_delta=losses[-1]-losses[3],finite_correct_gain=errors[3]-errors[-1])
     p=root/f'{unit}-b{slot}.npz'; np.savez_compressed(p,**arrays)
     # Independent saved-array reduction, including finite and central differences.
     with np.load(p) as z:
      for name,v in curves.items():
       assert [float(z[f'{name}_loss{ti}'].astype(float).mean()) for ti in range(len(ts))]==v['losses']; assert [int((z[f'{name}_pred{ti}']!=z['labels']).sum()) for ti in range(len(ts))]==v['errors']
     r=dict(seed=seed,stage=stage,layer=l,slot=slot,A=a,B=(i,d),raw=float(g[i])*d,ema=float(m[i])*d,rms=float(qc[i])*d,curves=curves); rows.append(r); perunit.append(r)
    dump(root/f'{unit}.json',perunit); units+=1; progress(experiment='E154',status='diagnostic',units=units,planned_units=36); print('E154 UNIT',units,flush=True)
 dump(root/'measurements.json',dict(times=ts,rows=rows)); aggregates=[]; lines=['# E154：感度と有限三値変更のずれ','','36固定状態・144候補、同じR8192で比較。普通のA8、感度用stable A8、下流量子化を外した診断を分離。最後の条件は別関数の診断で、元モデルの真の微分ではない。','']
 def bad(pred,actual): return pred < -1e-7 and actual > 1e-7
 for stage in STAGES:
  rs=[r for r in rows if r['stage']==stage]; part=dict(stage=stage,candidates=len(rs),raw_predicts_improve=sum(r['raw']<-1e-7 for r in rs),raw_improve_ordinary_worse=sum(bad(r['raw'],r['curves']['ordinary']['finite_ce_delta']) for r in rs),raw_improve_stable_direction01_worse=sum(bad(r['raw'],r['curves']['stable']['slopes']['0.01']) for r in rs),stable_direction01_improve_finite_worse=sum(bad(r['curves']['stable']['slopes']['0.01'],r['curves']['stable']['finite_ce_delta']) for r in rs),stable_finite_improve_ordinary_worse=sum(bad(r['curves']['stable']['finite_ce_delta'],r['curves']['ordinary']['finite_ce_delta']) for r in rs),quantized_vs_no_quant_finite_sign_disagree=sum(int(np.sign(r['curves']['ordinary']['finite_ce_delta'])!=np.sign(r['curves']['no_downstream_quant']['finite_ce_delta'])) for r in rs)); aggregates.append(part); lines.append('- '+stage+': '+json.dumps(part,ensure_ascii=False))
 ranks=[]
 for seed in range(3):
  for stage in STAGES:
   for l in [0,3,8,15]:
    rs=[r for r in rows if r['seed']==seed and r['stage']==stage and r['layer']==l]; losses=[r['curves']['ordinary']['losses'][-1] for r in rs]; errors=[r['curves']['ordinary']['errors'][-1] for r in rs]
    for rule in ['raw','ema','rms']:
     j=min(range(4),key=lambda k:rs[k][rule]); ranks.append(dict(seed=seed,stage=stage,layer=l,rule=rule,slot=j,ce_regret=losses[j]-min(losses),error_regret=errors[j]-min(errors)))
 dump(root/'summary.json',dict(aggregates=aggregates,rankings=ranks,seconds=time.perf_counter()-started)); lines+=['','raw/EMA/RMSの同一4候補内の実測CE・精度に対する順位損失はsummary.jsonに保存。各ずれは相互作用するため、件数を足して原因の寄与率としない。局所方向差分の半径依存を保存。原初期化での学習改善を測る実験ではない。']; body='\n'.join(lines)+'\n'; (root/'README.md').write_text(body); (HERE.parent/'doc/TDT-v6.0_E154_感度誤差の分解.md').write_text(body); dump(root/'INTEGRITY_AUDIT.json',dict(passed=True,states=36,candidates=144,ordinary_endpoints_exact=True,ema_reconstructed=True,saved_array_reduction=True)); dump(root/'FINAL_STATUS.json',dict(status='complete',states=36,candidates=144)); print('E154 COMPLETE',flush=True)

def summary_report(experiment,rows):
 root=ROOT/experiment; dump(root/'summary.json',dict(runs=rows,adopted=False)); lines=[f'# {experiment}：未整理課題の確認実験','','固定時間の終端検証精度が主。固定試行/CE-best/各試行の詳細はsummary.jsonとruns以下に保存。条件の詳細は事前プロトコルを参照。','', '|task|activation|stage|seed|generator|guard|accuracy%|parent gain pp|steps|accepted/ties|seconds|96 coverage|','|---|---|---|---:|---|---|---:|---:|---:|---|---:|---|']
 for r in rows: lines.append(f"|{r['task']}|{r['kind']}|{r['stage']}|{r['seed']}|{r['generator']}|{r['guard']}|{100*r['final_validation']['accuracy']:.2f}|{100*(r['final_validation']['accuracy']-r['parent_validation']['accuracy']):+.3f}|{r['steps']}|{r['accepted']}/{r['tie_accepted']}|{r['loop_seconds']:.2f}|{r['coverage96']}|")
 comparisons=[]
 groups=sorted(set((r['task'],r['kind'],r['stage']) for r in rows))
 for task,kind,stage in groups:
  rr=[r for r in rows if (r['task'],r['kind'],r['stage'])==(task,kind,stage)]; modes=sorted(set((r['generator'],r['guard']) for r in rr)); control=('nested','strict'); contrasts=[(mode,control) for mode in modes if mode!=control]
  if experiment=='E153': contrasts.append((('pair_rms','strict'),('pair_original','strict')))
  if experiment=='E156': contrasts.extend([(('pair_rms','tie_ce'),('nested','tie_ce')),(('pair_rms','tie_ce'),('pair_rms','strict'))])
  for mode,control in contrasts:
   aa=sorted([r for r in rr if (r['generator'],r['guard'])==mode],key=lambda r:r['seed']); bb=sorted([r for r in rr if (r['generator'],r['guard'])==control],key=lambda r:r['seed']); assert len(aa)==len(bb)==3
   ds=[100*(a['final_validation']['accuracy']-b['final_validation']['accuracy']) for a,b in zip(aa,bb)]; da=[100*(a['alternate_validation']['accuracy']-b['alternate_validation']['accuracy']) for a,b in zip(aa,bb)]; criterion=all(np.mean(d)>=.04-1e-9 and min(d)>=-1e-9 for d in [ds,da]) and all(np.mean([a[v]['accuracy']-a[p]['accuracy'] for a in aa])>=-1e-9 for v,p in [('final_validation','parent_validation'),('alternate_validation','alternate_parent_validation')]); fixed={str(step):[100*(a['fixed_steps'][str(step)]['primary']['accuracy']-b['fixed_steps'][str(step)]['primary']['accuracy']) if str(step) in a['fixed_steps'] and str(step) in b['fixed_steps'] else None for a,b in zip(aa,bb)] for step in FIXED}
   comp=dict(task=task,kind=kind,stage=stage,mode=mode,control=control,primary_pp=ds,alternate_pp=da,fixed_step_pp=fixed,accuracy_screen_passed=bool(criterion),all_six_runs_coverage96=all(a['coverage96'] for a in aa+bb)); comparisons.append(comp)
   lines.append(f"\n{task}/{kind}/{stage}: {mode} vs {control}: 平均 {np.mean(ds):+.4f}pp、seed差 {[round(v,4) for v in ds]}、別形状平均 {np.mean(da):+.4f}pp。探索基準 {criterion}、全6走96試行到達 {comp['all_six_runs_coverage96']}。")
 dump(root/'comparisons.json',comparisons); lines+=['','探索基準は統計的有意差検定ではない。基準未達はこの条件で支持なし、効果不存在の証明ではない。MNIST新分割には旧学習で見た画像があり、独立データとはしない。合成課題と活性化変更は一般性の限定的確認。固定時間・固定試行数で結論が異なる場合は分けて解釈する。']; body='\n'.join(lines)+'\n'; (root/'README.md').write_text(body); (HERE.parent/f'doc/TDT-v6.0_{experiment}_未整理課題の確認.md').write_text(body); dump(root/'INTEGRITY_AUDIT.json',dict(passed=True,runs=len(rows),per_run_audits_all_passed=all(read(root/'runs'/r['id']/'AUDIT.json')['passed'] for r in rows))); dump(root/'FINAL_STATUS.json',dict(status='complete',runs=len(rows),adopted=False)); print(experiment,'COMPLETE',len(rows),flush=True)

def finish():
 for n,h in read(ROOT/'source_hashes.json').items(): assert sha(ROOT/'sources'/n)==h and sha(HERE/n)==h
 for n,v in read(ROOT/'input_hashes.json').items(): assert sha(ROOT/'inputs'/n)==v['sha256'] and sha(Path(v['path']))==v['sha256']
 for task in ['mnist_fresh','synthetic']: assert sha(ROOT/f'{task}-data.pt')==read(ROOT/f'{task}-data-hash.json')['sha256']
 for e in ['E153','E154','E155','E156']: assert read(ROOT/e/'FINAL_STATUS.json')['status']=='complete' and read(ROOT/e/'INTEGRITY_AUDIT.json')['passed']
 dump(ROOT/'INTEGRITY_AUDIT.json',dict(passed=True,experiments=4,training_runs=120,diagnostic_candidates=144,source_input_data_hashes_verified=True)); dump(ROOT/'FINAL_STATUS.json',dict(status='complete',experiments=['E153','E154','E155','E156'],adopted=False)); progress(status='complete',training_runs=120)
 files=sorted(p for p in ROOT.rglob('*') if p.is_file()); manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files}; dump(ROOT/'archive_manifest.json',manifest); files.append(ROOT/'archive_manifest.json'); dest=HERE.parent/'doc/TDT-v6.0_E153-E156_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files: z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items(): assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n')
 status=HERE/'RESEARCH_STATUS_20260924.md'; status.write_text('## E153–E156 完了\n\n5課題の確認実験120走・固定状態144候補、監査/ZIP完了。各実験の結果: results/e153-e156-v60-20260926/E153〜E156/README.md。原初期化・別課題・同数採否を含む探索比較で最終採用なし。\n\n'+status.read_text())
 with (HERE.parent/'doc/tdt-v6-paper/README.md').open('a') as f:
  for e in ['E153','E154','E155','E156']:
   name=f'TDT-v6.0_{e}_'+('感度誤差の分解' if e=='E154' else '未整理課題の確認')+'.md'; f.write(f'\n- [{e}確認結果](../{name})\n')
 print('SUITE COMPLETE archive verified',flush=True)

@torch.no_grad()
def main():
 import signal
 def terminate(signum,frame):
  raise TimeoutError('Suite terminated by time cap or external signal')
 signal.signal(signal.SIGTERM,terminate)
 configs=freeze(); setup(0); progress(status='preparation'); old=getdata('mnist_old'); diagnostic(old); del old
 active=None; es=ev=alt=data=None
 for experiment in ['E153','E155','E156']:
  rows=[]
  for cfg in [c for c in configs if c['experiment']==experiment]:
   current=(cfg['task'],cfg['kind'])
   if current!=active:
    import gc
    del es,ev,alt,data; gc.collect(); torch.cuda.empty_cache(); prep=time.perf_counter(); data=getdata(cfg['task']); ev=KindEvaluator(256,cfg['kind']); alt=KindEvaluator(8192,cfg['kind']); pool=torch.cuda.graph_pool_handle(); es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation=cfg['kind'],pool=pool) for l in range(16)]; cp=parent(cfg)
    for l,e in enumerate(es):
     v=cp['evidence'][l]; st=dict(first=v['first'].numpy(),second=v['second'].numpy(),t=v['t']); measure(e,cp['codes'].cuda(),cp['scales'].cuda(),data[0][0][:8192],data[0][1][:8192],st)
    dump(ROOT/f'PREFLIGHT-{cfg["task"]}-{cfg["kind"]}.json',dict(passed=True,all16_graph_eager_ema=True,seconds=time.perf_counter()-prep)); active=current
   cp=parent(cfg); out=train(cfg,cp,es,ev,data); progress(experiment=experiment,status='audit',run=cfg['id'],runs_done=len(rows)); rows.append(audit_run(out,cp,ev,alt,data)); dump(ROOT/experiment/'partial_summary.json',dict(completed_runs=rows))
  summary_report(experiment,rows)
 finish()
if __name__=='__main__':
 try: main()
 except BaseException:
  if ROOT.exists(): dump(ROOT/'FAILED.json',dict(status='failed',traceback=traceback.format_exc())); progress(status='failed')
  traceback.print_exc(); raise
