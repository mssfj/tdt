"""Input-side conditioning before RMS; frozen inference model, no autodiff."""
import ast,hashlib,json,os,shutil,signal,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,setup,datasets,dump,checkpoint,matrices
from moment_vector_engine import MomentVectorEngine
from experiment_v59 import initial
from forward_coordinate_engine_v2 import model_trace
from diagnose_v60_e127 import stats
from diagnose_v60_e150 import cpu_moment,order_edges,reference_edges,measure
from diagnose_v60_e151 import pool_edges
from train_v60_e152 import put,state
from run_v60_e153_e156 import KindEvaluator,nested,accepts,choose_targets,codekey,vstats
ROOT=HERE/'results/e159-v60-20260928'; MODES=['control','diagonal','full']; STAGES=['early','late']; FIXED=[16,32,96,192]; ACTIVE=None

def read(p):return json.loads(p.read_text())
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def progress(**v):dump(ROOT/'RUNNING.json',dict(pid=os.getpid(),**v))
def data_rng(cfg):return np.random.default_rng(1595000+1000*cfg['replicate']+10*cfg['seed'])
def calibration_rng(cfg):return np.random.default_rng(1697000+1000*cfg['replicate']+10*cfg['seed'])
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
 shutil.copy2(HERE/'E159_HISTORY_EXTRACTION_PROTOCOL.md',ROOT/'sources');old=HERE/'results/e158-v60-20260927';refs={}
 assert read(old/'FINAL_STATUS.json')['archive_verified'] and read(old/'INTEGRITY_AUDIT.json')['passed'];hashes=read(old/'new_parent_hashes.json')
 for seed in [6,7,8]:
  p=old/'new_parents/runs'/f's{seed}'/'moment_control/last.pt';assert read(p.parent/'AUDIT.json')['passed'];assert sha(p)==hashes[str(p.relative_to(old))];name=f's{seed}-late.pt';shutil.copy2(p,ROOT/'inputs'/name);refs[name]=dict(path=str(p),sha256=sha(p))
 dump(ROOT/'source_hashes.json',{p.name:sha(p) for p in (ROOT/'sources').iterdir()});dump(ROOT/'input_hashes.json',refs);dump(ROOT/'CPU_PREFLIGHT.json',preflight_cpu())
@torch.no_grad()
def train(cfg,cp,es,ev,data):
 out=ROOT/'runs'/cfg['id']; out.mkdir(parents=True); (out/'attempts').mkdir(); dump(out/'config.json',cfg); prep=time.perf_counter(); c,s=cp['codes'].cuda(),cp['scales'].cuda(); x,y=data[0]; labels=y.cpu().numpy(); rng=data_rng(cfg)
 for e,v in zip(es,cp['evidence']):
  if cfg['statistics']=='carry':put(e,v)
  else:e.reset_statistics()
 v=vstats(ev,c,s,data); pv=v.copy()
 if 'validation' in cp: assert v['accuracy']==cp['validation']['accuracy'] and abs(v['loss']-cp['validation']['loss'])<1e-6
 step=accepted=tie_accepted=examples=0; best=v['loss']; visited={codekey(c)}; metrics=[]; extra_r=0.
 def save(name,seconds): checkpoint(out/name,c,s,cfg,step,validation=v,seconds=seconds,evidence=[e.state_dict() for e in es],data_rng=rng.bit_generator.state)
 save('initial.pt',0); save('best_ce.pt',0); prep=time.perf_counter()-prep; start=time.perf_counter(); last_eval=0.
 global ACTIVE
 ACTIVE=dict(mode=cfg['mode'],path=out/'conditioning',count=0); ACTIVE['path'].mkdir()
 rebuild_start=time.perf_counter()
 if cfg['statistics']=='rebuild':rebuild(es,c,s,data,cfg)
 rebuild_seconds=time.perf_counter()-rebuild_start; save('rebuilt.pt',time.perf_counter()-start)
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
 start=time.perf_counter(); cfg=read(out/'config.json'); row=read(out/'summary.json'); c=cp['codes'].clone(); s=cp['scales']; evidence=[dict(first=v['first'].numpy().copy(),second=v['second'].numpy().copy(),t=v['t']) for v in cp['evidence']] if cfg['statistics']=='carry' else zero_states(); cps={p.stem:load(p) for p in out.glob('*.pt')}; rng=data_rng(cfg); visited={codekey(c)}; labels=data[0][1].cpu().numpy(); records=[json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()]
 def check(step):
  for saved in cps.values():
   if saved['step']!=step: continue
   assert torch.equal(c,saved['codes']) and torch.equal(s,saved['scales']) and saved['data_rng']==rng.bit_generator.state
   for a,b in zip(evidence,saved['evidence']): assert a['t']==b['t'] and np.allclose(a['first'],b['first'].numpy(),atol=1e-9,rtol=1e-5) and np.allclose(a['second'],b['second'].numpy(),atol=1e-10,rtol=1e-5)
 # Initial states are zero; rebuilt states are checked after replaying calibration.
 initial_saved=cps.pop('initial'); best_initial=cps.pop('best_ce') if cps['best_ce']['step']==0 else None
 assert torch.equal(initial_saved['codes'],c)
 for a,b in zip(evidence,initial_saved['evidence']):assert a['t']==b['t'] and np.array_equal(a['first'],b['first'].numpy()) and np.array_equal(a['second'],b['second'].numpy())
 if best_initial is not None:assert torch.equal(best_initial['codes'],initial_saved['codes']) and best_initial['validation']==initial_saved['validation']
 if cfg['statistics']=='rebuild':replay_rebuild(out,cfg,evidence)
 check(0)
 for step,r in enumerate(records,1):
  l=(step-1)%16; lo,hi=OFF[l:l+2]; assert r['step']==step and r['layer']==l and r['rank']==((step-1)//16)%6
  with np.load(out/'attempts'/f'{step:05d}.npz') as z:
   pi,ri,si=rng.choice(len(labels),24576,replace=False).reshape(3,8192); coin=float(rng.random());
   verify_condition(out/'conditioning'/f"{(128 if cfg['statistics']=='rebuild' else 0)+step:05d}.npz",cfg['mode'],l,z['gp'])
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


ARMS=['carry','reset','rebuild','corrected']
def configs(seconds=180):
 result=[]
 for replicate in range(3):
  for seed in [6,7,8]:
   shift=(seed+replicate)%4;order=ARMS[shift:]+ARMS[:shift]
   for arm in order:result.append(dict(experiment='E159',seed=seed,replicate=replicate,stage='late',arm=arm,mode='diagonal' if arm=='corrected' else 'control',statistics='rebuild' if arm in ['rebuild','corrected'] else arm,generator='nested',guard='strict',seconds=seconds,task='mnist_old',kind='relu',id=f's{seed}-r{replicate}-{arm}'))
 return result

def report(rows):
 assert len(rows)==36 and len({(r['seed'],r['replicate'],r['arm']) for r in rows})==36
 comparisons=[];lines=['# E159：統計リセット・再構成・対角補正の抽出再現確認','','E158の原親seed6/7/8、各3抽出、4方式、各180秒。9走を独立した9初期化とは扱わない。追加計算費用込み終端検証精度が主、固定試行とCE-bestは別。','', '|親seed|抽出|方式|終端精度%|親比pp|試行|採択|再構成秒|合計秒|','|---:|---:|---|---:|---:|---:|---:|---:|---:|']
 for r in sorted(rows,key=lambda r:(r['seed'],r['replicate'],ARMS.index(r['arm']))):lines.append(f"|{r['seed']}|{r['replicate']}|{r['arm']}|{100*r['final_validation']['accuracy']:.2f}|{100*(r['final_validation']['accuracy']-r['parent_validation']['accuracy']):+.3f}|{r['steps']}|{r['accepted']}|{r['rebuild_seconds']:.2f}|{r['loop_seconds']:.2f}|")
 for candidate,control in [('reset','carry'),('rebuild','reset'),('rebuild','carry'),('corrected','rebuild'),('corrected','carry')]:
  paired=[];parents=[]
  for seed in [6,7,8]:
   ds=[];da=[]
   for rep in range(3):
    a=next(r for r in rows if (r['seed'],r['replicate'],r['arm'])==(seed,rep,candidate));b=next(r for r in rows if (r['seed'],r['replicate'],r['arm'])==(seed,rep,control));d=100*(a['final_validation']['accuracy']-b['final_validation']['accuracy']);alt=100*(a['alternate_validation']['accuracy']-b['alternate_validation']['accuracy']);ds.append(d);da.append(alt);fixed={str(n):100*(a['fixed_steps'][str(n)]['primary']['accuracy']-b['fixed_steps'][str(n)]['primary']['accuracy']) if str(n) in a['fixed_steps'] and str(n) in b['fixed_steps'] else None for n in FIXED};paired.append(dict(seed=seed,replicate=rep,primary_pp=d,alternate_pp=alt,fixed_step_pp=fixed,coverage96=bool(a['coverage96'] and b['coverage96'])))
   parents.append(dict(seed=seed,mean_pp=float(np.mean(ds)),sd_pp=float(np.std(ds,ddof=1)),alternate_mean_pp=float(np.mean(da)),alternate_sd_pp=float(np.std(da,ddof=1)),primary_differences=ds,alternate_differences=da))
  mean=float(np.mean([p['mean_pp'] for p in parents]));ma=float(np.mean([p['alternate_mean_pp'] for p in parents]));nonworse=sum(p['primary_pp']>=-1e-9 for p in paired);nwa=sum(p['alternate_pp']>=-1e-9 for p in paired);aa=[r for r in rows if r['arm']==candidate];parent_gain=float(np.mean([100*(a['final_validation']['accuracy']-a['parent_validation']['accuracy']) for a in aa]));parent_gain_alt=float(np.mean([100*(a['alternate_validation']['accuracy']-a['alternate_parent_validation']['accuracy']) for a in aa]));coverage=all(p['coverage96'] for p in paired);passed=bool(mean>=.04-1e-9 and ma>=.04-1e-9 and all(p['mean_pp']>=-1e-9 and p['alternate_mean_pp']>=-1e-9 for p in parents) and nonworse>=6 and nwa>=6 and parent_gain>=-1e-9 and parent_gain_alt>=-1e-9 and coverage)
  comparisons.append(dict(candidate=candidate,control=control,equal_parent_mean_pp=mean,alternate_equal_parent_mean_pp=ma,nonworse_pairs=nonworse,alternate_nonworse_pairs=nwa,mean_parent_gain_pp=parent_gain,alternate_mean_parent_gain_pp=parent_gain_alt,parents=parents,paired=paired,coverage96=coverage,screen_passed=passed));lines += [f'\n## {candidate} vs {control}',f'\n親を等重みとした平均差 {mean:+.4f}pp、別形状 {ma:+.4f}pp、非悪化 {nonworse}/9、別形状 {nwa}/9、探索基準 {passed}。','', '|親seed|平均差pp|抽出間SD pp|抽出ごとの差pp|','|---:|---:|---:|---|']
  for p in parents:lines.append(f"|{p['seed']}|{p['mean_pp']:+.4f}|{p['sd_pp']:.4f}|{[round(v,4) for v in p['primary_differences']]}|")
 correction=all(c['screen_passed'] for c in comparisons if c['candidate']=='corrected');reconstruction=next(c['screen_passed'] for c in comparisons if c['candidate']=='rebuild' and c['control']=='carry');decision=dict(correction_long_run_candidate=correction,reconstruction_vs_carry_supported=reconstruction,adopted=False,long_run_launched=False);dump(ROOT/'summary.json',dict(runs=rows,comparisons=comparisons,decision=decision));dump(ROOT/'comparisons.json',comparisons);dump(ROOT/'decision.json',decision);lines+=['','## 解釈範囲','','同じ3親の抽出再現性を測った探索比較。校正バッチと通常学習バッチを同時に変えており、ばらつきの原因を両者に分離した結果ではない。対照carryも精度採否を共通化。別形状は数値頑健性の補助。統計的有意差や母集団優位を主張せず、自動で長期実験/最終採用へ進めない。固定96等の結果とCE-bestはsummary.jsonを参照。',f'\n次段階候補判定：{decision}'];body='\n'.join(lines)+'\n';(ROOT/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E159_統計更新と抽出再現性.md').write_text(body)
 return decision

@torch.no_grad()
def build_engines(data,cp):
 pool=torch.cuda.graph_pool_handle();es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in range(16)]
 for l,e in enumerate(es):
  v=cp['evidence'][l];measure(e,cp['codes'].cuda(),cp['scales'].cuda(),data[0][0][:8192],data[0][1][:8192],dict(first=v['first'].numpy(),second=v['second'].numpy(),t=v['t']))
 return es

def finish(rows):
 report(rows)
 for n,h in read(ROOT/'source_hashes.json').items():assert sha(ROOT/'sources'/n)==h and sha(HERE/n)==h
 for n,v in read(ROOT/'input_hashes.json').items():assert sha(ROOT/'inputs'/n)==v['sha256'] and sha(Path(v['path']))==v['sha256']
 assert len(rows)==36 and all(read(ROOT/'runs'/r['id']/'AUDIT.json')['passed'] for r in rows)
 for r in rows:
  out=ROOT/'runs'/r['id'];expected=r['steps']+(128 if r['statistics']=='rebuild' else 0);assert len(list((out/'conditioning').glob('*.npz')))==expected and (out/'rebuild_ids.npy').exists()==(r['statistics']=='rebuild')
 dump(ROOT/'INTEGRITY_AUDIT.json',dict(passed=True,runs=36,source_input_hashes=True,reset_carry_rebuild_replayed=True,all_selected_guard_remeasured=True));progress(status='archiving',runs=36)
 files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='RUNNING.json');manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(ROOT/'archive_manifest.json',manifest);files.append(ROOT/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E159_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');dump(ROOT/'FINAL_STATUS.json',dict(status='complete',runs=36,archive_verified=True,adopted=False));progress(status='complete',runs=36)
 p=HERE/'RESEARCH_STATUS_20260924.md';p.write_text('## E159 完了\n\n統計継承/リセット/再構成/対角補正×3親×3抽出の36走と監査/ZIP完了。結果doc/TDT-v6.0_E159_統計更新と抽出再現性.md。親別平均・抽出間分散を区別。長期実験は自動開始していない。\n\n'+p.read_text())
 with (HERE.parent/'doc/tdt-v6-paper/README.md').open('a') as f:f.write('\n- [E159：統計更新と抽出再現性](../TDT-v6.0_E159_統計更新と抽出再現性.md)\n')
 print('E159 COMPLETE archive verified',flush=True)
@torch.no_grad()
def main():
 def terminate(signum,frame):raise TimeoutError('E159 terminated by signal/time cap')
 signal.signal(signal.SIGTERM,terminate);freeze();setup(0);progress(status='preparation');data=datasets()[:2];ev=KindEvaluator(256,'relu');alt=KindEvaluator(8192,'relu');es=build_engines(data,load(ROOT/'inputs/s6-late.pt'));dump(ROOT/'GPU_PREFLIGHT.json',dict(passed=True,all16_graph_eager_ema=True));queue=configs();dump(ROOT/'QUEUE.json',dict(runs=queue));rows=[]
 for cfg in queue:
  cp=load(ROOT/'inputs'/f"s{cfg['seed']}-late.pt");out=train(cfg,cp,es,ev,data);progress(status='audit',run=cfg['id'],runs_done=len(rows));rows.append(audit_run(out,cp,ev,alt,data));dump(ROOT/'partial_summary.json',dict(runs=rows))
 finish(rows)
if __name__=='__main__':
 try:main()
 except BaseException:
  if ROOT.exists():dump(ROOT/'FAILED.json',dict(traceback=traceback.format_exc()));progress(status='failed')
  traceback.print_exc();raise
