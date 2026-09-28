"""Input-side conditioning before RMS; frozen inference model, no autodiff."""
import ast,hashlib,json,os,shutil,signal,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,setup,datasets,dump,checkpoint,matrices
from moment_vector_engine import MomentVectorEngine
from forward_coordinate_engine_v2 import model_trace
from diagnose_v60_e127 import stats
from diagnose_v60_e150 import cpu_moment,order_edges,reference_edges,measure
from diagnose_v60_e151 import pool_edges
from train_v60_e152 import put,state
from run_v60_e153_e156 import KindEvaluator,nested,accepts,choose_targets,codekey,vstats
ROOT=HERE/'results/e157-v60-20260927'; MODES=['control','diagonal','full']; STAGES=['early','middle','late']; FIXED=[16,32,96,192]; ACTIVE=None

def read(p):return json.loads(p.read_text())
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def progress(**v):dump(ROOT/'RUNNING.json',dict(pid=os.getpid(),**v))
def data_rng(cfg):return np.random.default_rng(1575000+100*cfg['seed']+STAGES.index(cfg['stage']))
def calibration_rng(cfg):return np.random.default_rng(1577000+100*cfg['seed']+STAGES.index(cfg['stage']))
def zero_states():return [dict(first=np.zeros(int(OFF[l+1]-OFF[l]),np.float32),second=np.zeros(int(OFF[l+1]-OFF[l]),np.float32),t=0) for l in range(16)]
def condition(g,C,mode,layer):
 if mode=='control':return g.copy()
 G=torch.from_numpy(g.reshape(SHAPES[layer])).double(); cc=torch.from_numpy(C).double(); a=max(float(cc.diag().mean()),1e-8)
 if mode=='diagonal': H=a*G/(cc.diag()+.1*a)
 else: H=a*torch.linalg.solve(cc+.1*a*torch.eye(cc.shape[0],dtype=torch.float64),G.T).T
 hn=float(torch.linalg.vector_norm(H)); gn=float(torch.linalg.vector_norm(G))
 if hn>0:H*=gn/hn
 assert bool(torch.isfinite(H).all());return H.float().flatten().numpy().copy()
def reference_condition(g,C,mode,layer):
 if mode=='control':return g.copy()
 G=g.reshape(SHAPES[layer]).astype(np.float64);cc=C.astype(np.float64);a=max(np.trace(cc)/len(cc),1e-8)
 H=a*G/(np.diag(cc)+.1*a) if mode=='diagonal' else a*np.linalg.solve(cc+.1*a*np.eye(len(cc)),G.T).T
 hn=np.linalg.norm(H)
 if hn>0:H*=np.linalg.norm(G)/hn
 return H.astype(np.float32).ravel()
@torch.no_grad()
def raw(e,c,s,x,y,need_c=True):
 global LAST_TIMING
 begin=time.perf_counter()
 e.load(c,s,x,y,None);e.graph.replay();g=e.gradient.cpu().numpy().copy();C=np.empty((0,0),np.float32); measured=time.perf_counter()
 if need_c:
  X=model_trace(x,matrices(c,s),e.activation)['inputs'][e.layer];C=(X.T@X/len(X)).cpu().numpy().copy()
 LAST_TIMING=dict(sensitivity_seconds=measured-begin,input_moment_seconds=time.perf_counter()-measured)
 return g,C
@torch.no_grad()
def sample(e,c,s,x,y,v):
 mode=ACTIVE['mode'];g,C=raw(e,c,s,x,y,mode!='control');begin=time.perf_counter();h=condition(g,C,mode,e.layer);ACTIVE['conditioning_seconds']=ACTIVE.get('conditioning_seconds',0.)+LAST_TIMING['input_moment_seconds']+time.perf_counter()-begin;st,q=cpu_moment(v,h);put(e,st);ACTIVE['count']+=1
 np.savez_compressed(ACTIVE['path']/f"{ACTIVE['count']:05d}.npz",raw=g,C=C,corrected=h,layer=e.layer)
 return h,q,st
@torch.no_grad()
def rebuild(es,c,s,data,cfg):
 rng=calibration_rng(cfg);ids=[]
 for b in range(8):
  ix=rng.choice(len(data[0][0]),8192,replace=False);ids.append(ix)
  for e in es:sample(e,c,s,data[0][0][ix],data[0][1][ix],state(e))
  progress(status='rebuilding',run=cfg['id'],batch=b+1,total=8)
 np.save(ACTIVE['path'].parent/'rebuild_ids.npy',np.stack(ids))
def verify_condition(path,mode,l,expected=None):
 with np.load(path) as z:
  assert int(z['layer'])==l;h=reference_condition(z['raw'],z['C'],mode,l);assert np.allclose(h,z['corrected'],atol=1e-9,rtol=1e-5)
  if expected is not None:assert np.array_equal(z['corrected'],expected)
  return z['corrected'].copy()
def replay_rebuild(out,cfg,evidence):
 ids=np.load(out/'rebuild_ids.npy');rng=calibration_rng(cfg)
 for b in range(8):
  assert np.array_equal(ids[b],rng.choice(50000,8192,replace=False))
  for l in range(16):h=verify_condition(out/'conditioning'/f'{b*16+l+1:05d}.npz',cfg['mode'],l);evidence[l],_=cpu_moment(evidence[l],h)

def preflight_cpu():
 rng=np.random.default_rng(15799);cases=0
 for l in [0,3,15]:
  d=SHAPES[l][1];g=rng.standard_normal(np.prod(SHAPES[l])).astype(np.float32)
  for C in [np.eye(d,dtype=np.float32),np.zeros((d,d),np.float32),np.diag(np.geomspace(1e-8,1,d)).astype(np.float32)]:
   for mode in MODES:
    h=condition(g,C,mode,l);hh=reference_condition(g,C,mode,l);assert np.allclose(h,hh,atol=1e-9,rtol=1e-5);assert np.isclose(np.linalg.norm(h),np.linalg.norm(g),rtol=1e-5);cases+=1
    assert np.count_nonzero(condition(np.zeros_like(g),C,mode,l))==0
  X=rng.standard_normal((d+10,d)).astype(np.float32);C=X.T@X/len(X)
  for mode in MODES:assert np.allclose(condition(g,C,mode,l),reference_condition(g,C,mode,l),atol=1e-9,rtol=1e-5);cases+=1
 return dict(passed=True,cases=cases,zero_gradients=True)
def freeze():
 ROOT.mkdir(exist_ok=False);(ROOT/'sources').mkdir();(ROOT/'inputs').mkdir();todo=[Path(__file__).stem];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');shutil.copy2(p,ROOT/'sources'/p.name)
  for node in ast.walk(ast.parse(p.read_text())):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E157_INPUT_CONDITIONING_PROTOCOL.md',ROOT/'sources');old=HERE/'results/e150-v60-20260926';manifest=read(old/'archive_manifest.json');refs={}
 for seed in range(3):
  for stage in STAGES:
   p=old/'inputs'/f's{seed}-{stage}.pt';assert sha(p)==manifest[str(p.relative_to(HERE.parent))];shutil.copy2(p,ROOT/'inputs'/p.name);refs[p.name]=dict(path=str(p),sha256=sha(p))
 dump(ROOT/'source_hashes.json',{p.name:sha(p) for p in (ROOT/'sources').iterdir()});dump(ROOT/'input_hashes.json',refs);dump(ROOT/'CPU_PREFLIGHT.json',preflight_cpu())
@torch.no_grad()
def train(cfg,cp,es,ev,data):
 out=ROOT/'runs'/cfg['id']; out.mkdir(parents=True); (out/'attempts').mkdir(); dump(out/'config.json',cfg); prep=time.perf_counter(); c,s=cp['codes'].cuda(),cp['scales'].cuda(); x,y=data[0]; labels=y.cpu().numpy(); rng=data_rng(cfg)
 for e in es: e.reset_statistics()
 v=vstats(ev,c,s,data); pv=v.copy()
 if 'validation' in cp: assert v['accuracy']==cp['validation']['accuracy'] and abs(v['loss']-cp['validation']['loss'])<1e-6
 step=accepted=tie_accepted=examples=0; best=v['loss']; visited={codekey(c)}; metrics=[]; extra_r=0.
 def save(name,seconds): checkpoint(out/name,c,s,cfg,step,validation=v,seconds=seconds,evidence=[e.state_dict() for e in es],data_rng=rng.bit_generator.state)
 save('initial.pt',0); save('best_ce.pt',0); prep=time.perf_counter()-prep; start=time.perf_counter(); last_eval=0.
 global ACTIVE
 ACTIVE=dict(mode=cfg['mode'],path=out/'conditioning',count=0); ACTIVE['path'].mkdir()
 rebuild_start=time.perf_counter(); rebuild(es,c,s,data,cfg); rebuild_seconds=time.perf_counter()-rebuild_start; save('rebuilt.pt',time.perf_counter()-start)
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
  progress(experiment=cfg['experiment'],status='training',run=cfg['id'],step=step,accepted=accepted,mode=cfg['mode'],seconds=time.perf_counter()-start)
  if time.perf_counter()-start>=cfg['seconds']:
   if not metrics or metrics[-1]['step']!=step: record()
   break
 save('last.pt',time.perf_counter()-start); row=dict(**cfg,steps=step,accepted=accepted,tie_accepted=tie_accepted,scoring_examples=examples,extra_r_seconds=extra_r,loop_seconds=time.perf_counter()-start,preparation_seconds=prep,parent_validation=pv,final_validation=v,best_validation=load(out/'best_ce.pt')['validation'],coverage96=step>=96,rebuild_seconds=rebuild_seconds,conditioning_seconds=ACTIVE.get('conditioning_seconds',0.))
 dump(out/'summary.json',row); print(cfg['experiment'],'TRAIN',cfg['id'],step,accepted,v['accuracy'],flush=True); return out

@torch.no_grad()
def audit_run(out,cp,ev,alt,data):
 start=time.perf_counter(); cfg=read(out/'config.json'); row=read(out/'summary.json'); c=cp['codes'].clone(); s=cp['scales']; evidence=zero_states(); cps={p.stem:load(p) for p in out.glob('*.pt')}; rng=data_rng(cfg); visited={codekey(c)}; labels=data[0][1].cpu().numpy(); records=[json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()]
 def check(step):
  for saved in cps.values():
   if saved['step']!=step: continue
   assert torch.equal(c,saved['codes']) and torch.equal(s,saved['scales']) and saved['data_rng']==rng.bit_generator.state
   for a,b in zip(evidence,saved['evidence']): assert a['t']==b['t'] and np.allclose(a['first'],b['first'].numpy(),atol=1e-9,rtol=1e-5) and np.allclose(a['second'],b['second'].numpy(),atol=1e-10,rtol=1e-5)
 # Initial states are zero; rebuilt states are checked after replaying calibration.
 initial_saved=cps.pop('initial'); best_initial=cps.pop('best_ce') if cps['best_ce']['step']==0 else None
 assert torch.equal(initial_saved['codes'],c)
 for v in initial_saved['evidence']: assert v['t']==0 and not bool(v['first'].any()) and not bool(v['second'].any())
 replay_rebuild(out,cfg,evidence)
 check(0)
 for step,r in enumerate(records,1):
  l=(step-1)%16; lo,hi=OFF[l:l+2]; assert r['step']==step and r['layer']==l and r['rank']==((step-1)//16)%6
  with np.load(out/'attempts'/f'{step:05d}.npz') as z:
   pi,ri,si=rng.choice(len(labels),24576,replace=False).reshape(3,8192); coin=float(rng.random());
   verify_condition(out/'conditioning'/f'{128+step:05d}.npz',cfg['mode'],l,z['gp'])
   assert r['coin']==coin and np.array_equal(pi,z['P']) and np.array_equal(ri,z['R']) and np.array_equal(si,z['S']); evidence[l],qp=cpu_moment(evidence[l],z['gp']); assert np.allclose(qp,z['qp'],atol=1e-5,rtol=1e-4)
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

@torch.no_grad()
def diagnose(configs,es,ev,alt,data,layers=(0,3,8,15)):
 root=ROOT/'diagnostic';root.mkdir();rows=[];x,y=data[0];labels=y.cpu().numpy();start=time.perf_counter()
 for cfg in configs:
  cp=load(ROOT/'inputs'/f"s{cfg['seed']}-{cfg['stage']}.pt");c,s=cp['codes'].cuda(),cp['scales'].cuda();rng=calibration_rng(cfg);cal=np.stack([rng.choice(len(x),8192,replace=False) for _ in range(8)]);prng=data_rng(cfg);pi,ri,si=prng.choice(len(x),24576,replace=False).reshape(3,8192)
  for l in layers:
   lo,hi=OFF[l:l+2];base=c[lo:hi].cpu().numpy();states={m:zero_states()[l] for m in MODES};arrays=dict(P=pi,S=si,calibration_ids=cal);unit=f"s{cfg['seed']}-{cfg['stage']}-l{l:02d}";timing={m:0. for m in MODES}
   for b,ix in enumerate(cal):
    g,C=raw(es[l],c,s,x[ix],y[ix]);arrays[f'raw{b}']=g;arrays[f'C{b}']=C
    for mode in MODES:
     t=time.perf_counter();h=condition(g,C,mode,l);assert np.allclose(h,reference_condition(g,C,mode,l),atol=1e-9,rtol=1e-5);states[mode],_=cpu_moment(states[mode],h);timing[mode]+=time.perf_counter()-t
   g,C=raw(es[l],c,s,x[pi],y[pi]);arrays['rawP']=g;arrays['CP']=C;common={}
   for b,e in [(256,ev),(8192,alt)]:
    loss,pred=e.full(c,s,x,y);arrays[f'base_loss{b}']=loss;arrays[f'base_pred{b}']=pred;common[b]=(loss,pred)
   _,base_s=ev.full(c,s,x[si],y[si]);base_s_error=int((base_s!=labels[si]).sum());arrays['base_S']=base_s
   for mode in MODES:
    h=condition(g,C,mode,l);assert np.allclose(h,reference_condition(g,C,mode,l),atol=1e-9,rtol=1e-5);st,q=cpu_moment(states[mode],h);arrays[mode+'_q']=q;zs=nested(base,q);errors_s=[base_s_error];gains={256:[0],8192:[0]};keys=[];targets=[c];candidate_errors={256:[],8192:[]}
    for j,z in enumerate(zs,1):
     cc=c.clone();cc[lo:hi]=torch.from_numpy(z).cuda();targets.append(cc);keys.append(codekey(cc));assert bool((cc.abs()<=1).all()) and bool(((cc.to(torch.int16)-c).abs()<=1).all())
     _,pred=ev.full(cc,s,x[si],y[si]);arrays[f'{mode}_S{j}']=pred;errors_s.append(int((pred!=labels[si]).sum()))
     for b,e in [(256,ev),(8192,alt)]:
      ls,pr=e.full(cc,s,x,y);arrays[f'{mode}_loss{b}_{j}']=ls;arrays[f'{mode}_pred{b}_{j}']=pr;gain=int((pr==labels).sum()-(common[b][1]==labels).sum());gains[b].append(gain);candidate_errors[b].append(int((pr!=labels).sum()))
    j=min(range(7),key=lambda k:errors_s[k]);take=gains[256][j]>0;v=vstats(ev,targets[j] if take else c,s,data)
    rows.append(dict(seed=cfg['seed'],stage=cfg['stage'],layer=l,mode=mode,slots=6,unique_candidates=len(set(keys)),nochange_slots=sum(k==codekey(c) for k in keys),positive_slots=sum(v>0 for v in gains[256][1:]),positive_slots_alt=sum(v>0 for v in gains[8192][1:]),best_train_gain=max(gains[256]),best_train_gain_alt=max(gains[8192]),S_errors=errors_s,gains=gains,selected=j,selected_train_gain=gains[256][j],missed_available=bool(max(gains[256])>0 and gains[256][j]<=0),regret=max(gains[256])-max(0,gains[256][j]),accepted=take,selected_guarded_validation=v,conditioning_cpu_seconds=timing[mode]))
   p=root/(unit+'.npz');np.savez_compressed(p,**arrays)
   with np.load(p) as z:
    for r in rows[-3:]:
     mode=r['mode'];assert [base_s_error]+[int((z[f'{mode}_S{j}']!=labels[si]).sum()) for j in range(1,7)]==r['S_errors']
     for b in [256,8192]:assert [0]+[int((z[f'{mode}_pred{b}_{j}']==labels).sum()-(z[f'base_pred{b}']==labels).sum()) for j in range(1,7)]==r['gains'][b]
   progress(status='fixed_diagnostic',unit=unit,units_done=len(rows)//3);print('E157 DIAGNOSTIC',unit,flush=True)
 dump(root/'summary.json',dict(rows=rows,seconds=time.perf_counter()-start,endpoint_training=False));dump(root/'AUDIT.json',dict(passed=True,units=len(rows)//3,condition_reference=True,saved_predictions_reduced=True));diagnostic_report(rows)

def diagnostic_report(rows):
 lines=['# E157 固定状態の候補診断','','学習軌跡ではない。S選択後に全train厳密改善guardを適用。全trainのbestは候補集合内の診断用上限。','', '|段階|方式|改善slot/全slot|改善あり状態|S取り逃し|best正解増合計|regret合計|','|---|---|---:|---:|---:|---:|---:|']
 for stage in sorted(set(r['stage'] for r in rows)):
  for mode in MODES:
   rs=[r for r in rows if r['stage']==stage and r['mode']==mode];lines.append(f"|{stage}|{mode}|{sum(r['positive_slots'] for r in rs)}/{6*len(rs)}|{sum(r['best_train_gain']>0 for r in rs)}|{sum(r['missed_available'] for r in rs)}|{sum(r['best_train_gain'] for r in rs)}|{sum(r['regret'] for r in rs)}|")
 (ROOT/'diagnostic/README.md').write_text('\n'.join(lines)+'\n')

def report(rows):
 dump(ROOT/'summary.json',dict(runs=rows,adopted=False));comparisons=[];lines=['# E157：入力二次モーメントによる候補感度の補正','','同じ8バッチ・全16層で統計をゼロから再構成、その費用込み180秒。モデルは不変。既存carry対照との比較ではない。','', '|段階|seed|方式|終端精度%|親比pp|CE|試行/採択|再構成秒|合計秒|','|---|---:|---|---:|---:|---:|---|---:|---:|']
 for r in rows:lines.append(f"|{r['stage']}|{r['seed']}|{r['mode']}|{100*r['final_validation']['accuracy']:.2f}|{100*(r['final_validation']['accuracy']-r['parent_validation']['accuracy']):+.3f}|{r['final_validation']['loss']:.7f}|{r['steps']}/{r['accepted']}|{r['rebuild_seconds']:.2f}|{r['loop_seconds']:.2f}|")
 for stage in STAGES:
  for mode,control in [('diagonal','control'),('full','control'),('full','diagonal')]:
   a=sorted([r for r in rows if r['stage']==stage and r['mode']==mode],key=lambda r:r['seed']);b=sorted([r for r in rows if r['stage']==stage and r['mode']==control],key=lambda r:r['seed']);assert len(a)==len(b)==3
   ds=[100*(u['final_validation']['accuracy']-v['final_validation']['accuracy']) for u,v in zip(a,b)];da=[100*(u['alternate_validation']['accuracy']-v['alternate_validation']['accuracy']) for u,v in zip(a,b)];passed=all(np.mean(d)>=.04-1e-9 and min(d)>=-1e-9 for d in [ds,da]) and all(np.mean([u[k]['accuracy']-u[p]['accuracy'] for u in a])>=-1e-9 for k,p in [('final_validation','parent_validation'),('alternate_validation','alternate_parent_validation')]);fixed={str(n):[100*(u['fixed_steps'][str(n)]['primary']['accuracy']-v['fixed_steps'][str(n)]['primary']['accuracy']) if str(n) in u['fixed_steps'] and str(n) in v['fixed_steps'] else None for u,v in zip(a,b)] for n in FIXED};comparisons.append(dict(stage=stage,mode=mode,control=control,primary_pp=ds,alternate_pp=da,fixed_step_pp=fixed,confirmation_candidate=bool(passed and control=='control')));lines.append(f"\n{stage}: {mode} vs {control}: seed差{[round(v,4) for v in ds]}、平均{np.mean(ds):+.4f}pp、別形状平均{np.mean(da):+.4f}pp、探索基準{passed}。")
 lines+=['','補正は生感度に適用し、その後RMS化。対角補正の定常的な尺度変化はRMSで相殺され得る。固定96試行・CE-best・診断slot重複数はJSON参照。精度で判断し、短期探索のみで最終採用しない。'];body='\n'.join(lines)+'\n';(ROOT/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E157_入力二次モーメント補正.md').write_text(body);dump(ROOT/'comparisons.json',comparisons)

def finish(rows):
 report(rows)
 for n,h in read(ROOT/'source_hashes.json').items():assert sha(ROOT/'sources'/n)==h and sha(HERE/n)==h
 for n,v in read(ROOT/'input_hashes.json').items():assert sha(ROOT/'inputs'/n)==v['sha256'] and sha(Path(v['path']))==v['sha256']
 assert len(rows)==27 and all(read(ROOT/'runs'/r['id']/'AUDIT.json')['passed'] for r in rows)
 dump(ROOT/'INTEGRITY_AUDIT.json',dict(passed=True,runs=27,source_input_hashes=True,rebuild_and_training_conditioning_reference=True,all_code_ema_rng_checkpoints=True,all_selected_guard_remeasured=True));progress(status='archiving',runs=27)
 files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='RUNNING.json');manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(ROOT/'archive_manifest.json',manifest);files.append(ROOT/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E157_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');dump(ROOT/'FINAL_STATUS.json',dict(status='complete',runs=27,archive_verified=True,adopted=False));progress(status='complete',runs=27)
 p=HERE/'RESEARCH_STATUS_20260924.md';p.write_text('## E157 完了\n\n入力二次モーメント補正の固定状態診断と27連続走、監査/ZIP完了。結果doc/TDT-v6.0_E157_入力二次モーメント補正.md。最終採用なし。\n\n'+p.read_text())
 with (HERE.parent/'doc/tdt-v6-paper/README.md').open('a') as f:f.write('\n- [E157：入力二次モーメント補正](../TDT-v6.0_E157_入力二次モーメント補正.md)\n')
 print('E157 COMPLETE archive verified',flush=True)
@torch.no_grad()
def main():
 def terminate(signum,frame):raise TimeoutError('E157 terminated by signal/time cap')
 signal.signal(signal.SIGTERM,terminate);freeze();setup(0);progress(status='preparation');data=datasets()[:2];ev=KindEvaluator(256,'relu');alt=KindEvaluator(8192,'relu');pool=torch.cuda.graph_pool_handle();es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in range(16)];cp=load(ROOT/'inputs/s0-early.pt');start=time.perf_counter()
 for l,e in enumerate(es):
  v=cp['evidence'][l];measure(e,cp['codes'].cuda(),cp['scales'].cuda(),data[0][0][:8192],data[0][1][:8192],dict(first=v['first'].numpy(),second=v['second'].numpy(),t=v['t']))
 dump(ROOT/'GPU_PREFLIGHT.json',dict(passed=True,all16_graph_eager_ema=True,seconds=time.perf_counter()-start));configs=[dict(seed=seed,stage=stage) for stage in STAGES for seed in range(3)];diagnose(configs,es,ev,alt,data);rows=[]
 for p in configs:
  cp=load(ROOT/'inputs'/f"s{p['seed']}-{p['stage']}.pt");shift=(p['seed']+STAGES.index(p['stage']))%3
  for mode in MODES[shift:]+MODES[:shift]:
   cfg=dict(**p,mode=mode,experiment='E157',generator='nested',guard='strict',seconds=180,task='mnist_old',kind='relu',id=f"s{p['seed']}-{p['stage']}-{mode}");out=train(cfg,cp,es,ev,data);progress(status='audit',run=cfg['id'],runs_done=len(rows));rows.append(audit_run(out,cp,ev,alt,data));dump(ROOT/'partial_summary.json',dict(runs=rows))
 finish(rows)
if __name__=='__main__':
 try:main()
 except BaseException:
  if ROOT.exists():dump(ROOT/'FAILED.json',dict(traceback=traceback.format_exc()));progress(status='failed')
  traceback.print_exc();raise
