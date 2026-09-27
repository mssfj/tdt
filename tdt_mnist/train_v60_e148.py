"""E148 numerical-shape robust full-train accuracy guard."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump,checkpoint
from moment_vector_engine import MomentVectorEngine
from margin_moment_engine import MarginMomentEngine,proposal_loss
from diagnose_v60_e127 import Evaluator,stats
from diagnose_v60_e134 import ranked
from forward_coordinate_engine_v2 import KS
R=HERE/'results/e148-v60-20260926'
MODES=['primary_guard','dual_guard']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def select_index(mode,blocks):return int(np.argmin(blocks[0]['errors']))
def guard_accept(mode,blocks):
 return bool(blocks and blocks[0]['errors'][1]<blocks[0]['errors'][0] and (mode=='primary_guard' or blocks[1]['errors'][1]<=blocks[1]['errors'][0]))
def reference_select(mode,blocks):return min(range(len(blocks[0]['errors'])),key=lambda j:(blocks[0]['errors'][j],j))
def reference_guard(mode,blocks):
 if not blocks:return False
 gains=[b['errors'][0]-b['errors'][1] for b in blocks]
 return gains[0]>0 and (mode=='primary_guard' or min(gains)>=0)
def partition(seed):
 ids=np.random.default_rng(1437000+seed).permutation(50000);fold=np.empty(50000,dtype=np.int8);fold[ids]=np.repeat(np.arange(4),12500);return fold
def cpu_audit():
 cases=0
 for b0 in range(6):
  for a0 in range(6):
   for b1 in range(6):
    for a1 in range(6):
     blocks=[dict(errors=[b0,a0]),dict(errors=[b1,a1])]
     for mode in MODES:
      bs=blocks[:1] if mode=='primary_guard' else blocks
      expected=(b0>a0) and (mode=='primary_guard' or b1>=a1)
      assert guard_accept(mode,bs)==reference_guard(mode,bs)==expected;cases+=1
 rng=np.random.default_rng(1480000)
 for _ in range(1000):
  blocks=[dict(errors=rng.integers(0,20,7).tolist())]
  for mode in MODES:assert select_index(mode,blocks)==reference_select(mode,blocks)
 return dict(passed=True,exhaustive_guard_cases=cases,selection_cases=2000)
def offset_for(mode,step):return 0
def freeze():
 R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();inp=R/'inputs';inp.mkdir();todo=[Path(__file__).stem];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');body=p.read_text();shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(body)):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E148_NUMERICAL_GUARD_PROTOCOL.md',src)
 old=HERE/'results/e134-v60-20260925';assert read(old/'INTEGRITY_AUDIT.json')['passed'];refs=read(old/'input_hashes.json')
 for v in refs.values():
  p=old/'inputs'/v['copy'];assert sha(p)==v['sha256'];assert sha(Path(v['path']))==v['sha256'];shutil.copy2(p,inp/v['copy'])
 for n in ['moment_vector_engine.py','forward_coordinate_engine_v2.py','experiment_v59.py','diagnose_v60_e127.py']:
  assert sha(HERE/n)==read(old/'source_hashes.json')[n]
 old96=HERE/'results/e96-v60-20260921';assert sha(HERE/'margin_moment_engine.py')==sha(old96/'sources/margin_moment_engine.py');dump(R/'HISTORICAL_ENGINE_IDENTITY.json',dict(passed=True,e96_margin_engine_sha256=sha(HERE/'margin_moment_engine.py')))
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()});dump(R/'CPU_AUDIT.json',cpu_audit())

def restore(es,cp):
 for e,v in zip(es,cp['evidence']):
  e.first.copy_(v['first']);e.second.copy_(v['second']);e.t=v['t'];assert torch.equal(e.first.cpu(),v['first']) and torch.equal(e.second.cpu(),v['second']) and e.t==v['t']
@torch.no_grad()
def preflight(es,cp,data):
 c,s=cp['codes'].cuda(),cp['scales'].cuda();x,y=data[0];rng=np.random.default_rng(1431000);expected=[];restore(es,cp)
 for e in es:
  e.load(c,s,x[:8192],y[:8192],rng);a,g=e.run();expected.append((a.cpu().clone(),g.cpu().clone()))
  if e.objective=='ce':
   aa,gg=MomentVectorEngine.run(e);assert torch.equal(a,aa) and torch.equal(g,gg)
 for l in list(range(16))+list(reversed(range(16))):
  e=es[l];e.graph.replay();a,g=expected[l];assert torch.equal(a,e.output.cpu()) and torch.equal(g,e.gradient.cpu())
 for l,e in enumerate(es):
  e.propose(c,s,x[:8192],y[:8192],rng);v=cp['evidence'][l];g=e.gradient.cpu().double();m=.9*v['first'].double()+.1*g;vv=.99*v['second'].double()+.01*g*g
  assert torch.allclose(e.first.cpu().double(),m,atol=1e-9,rtol=1e-5) and torch.allclose(e.second.cpu().double(),vv,atol=1e-10,rtol=1e-5);assert e.t==v['t']+1
 restore(es,cp)
 return dict(passed=True,graph_eager_forward_reverse=True,ema_numpy_equivalent_fp64_verified=True,statistics_restored=True,objective=es[0].objective,ce_legacy_engine_exact=es[0].objective=='ce')
@torch.no_grad()
def train(seed,mode,cp,es,ev,alt,data):
 out=R/'runs'/f's{seed}'/mode;out.mkdir(parents=True);prep=time.perf_counter();restore(es,cp);c,s=cp['codes'].cuda(),cp['scales'].cuda();fixed=s.clone();x,y=data[0];dr=np.random.default_rng(1485000+seed);vr=np.random.default_rng(1486000+seed)
 fold=partition(seed);np.save(out/'partition.npy',fold)
 cfg=dict(seed=seed,mode=mode,proposal_objective='ce',selection_objective='batch_accuracy',guard_objective=mode,alternate_guard_chunk=8192,seconds=60,proposal_batch=8192,scoring_chunk=256,data_seed=1485000+seed,statistics='carry',primary='terminal_accuracy',test_evaluations=0);dump(out/'config.json',cfg)
 def val():
  ls,pr=ev.full(c,s,*data[1]);return stats(ls,pr,data[1][1].cpu().numpy())
 v=val();assert v['accuracy']==cp['validation']['accuracy'] and abs(v['loss']-cp['validation']['loss'])<1e-6;step=accepted=changes=score_examples=0;best=v['loss'];beststep=0;metrics=[];gradients={};first_arrays={}
 def save(name,elapsed):checkpoint(out/name,c,s,cfg,step,validation=v,seconds=elapsed,evidence=[e.state_dict() for e in es],data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
 save('initial.pt',0);save('best_ce.pt',0);prep=time.perf_counter()-prep;start=time.perf_counter();last_eval=0
 def record(elapsed):
  row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],accepted=accepted,changes=changes,scoring_examples=score_examples);metrics.append(row);dump(out/'metrics.json',metrics);dump(R/'RUNNING.json',dict(status='training',pid=os.getpid(),seed=seed,mode=mode,**row))
 record(0)
 with (out/'steps.jsonl').open('w') as log:
  while True:
   step+=1;l=(step-1)%16;pi,si,gi=dr.choice(len(x),3*8192,replace=False).reshape(3,8192);e=es[l];base=c[OFF[l]:OFF[l+1]];actual=e.propose(c,s,x[pi],y[pi],vr).clone();score=e.first/(1-.9**e.t)/((e.second/(1-.99**e.t)).sqrt()+1e-8);offset=offset_for(mode,step);targets=[base.clone()]+ranked(base,score,offset=offset)
   if offset==0:assert torch.equal(torch.stack(targets),actual)
   gradients[f'g{step}']=e.gradient.cpu().numpy().copy();gradients[f'q{step}']=score.cpu().numpy().copy()
   def score_batch(zs,ids,name,evaluator=ev):
    nonlocal score_examples
    ce=[];errors=[];group_errors=[]
    for j,z in enumerate(zs):
     cc=c.clone();cc[OFF[l]:OFF[l+1]]=z;ls,pr=evaluator.full(cc,s,x[ids],y[ids]);ce.append(float(ls.astype(float).mean()));errors.append(int((pr!=y[ids].cpu().numpy()).sum()));score_examples+=len(ids)
     if name=='G1':group_errors.append(np.bincount(fold[ids],weights=(pr!=y[ids].cpu().numpy()).astype(int),minlength=4).astype(int).tolist())
     if step==1:first_arrays[f'{name}_loss_{j}']=ls;first_arrays[f'{name}_pred_{j}']=pr
    if step==1:first_arrays[f'{name}_ids']=ids.copy()
    return dict(ce=ce,errors=errors,group_errors=group_errors)
   sids=si
   gids=np.arange(len(x))
   sb=[score_batch(targets,sids,'S1')]
   j=select_index(mode,sb);assert j==reference_select(mode,sb);local=targets[j];ci=torch.nonzero(local!=base).flatten();gb=[]
   if len(ci):
    gb=[score_batch([base,local],gids,'G1')]
    if mode=='dual_guard':gb.append(score_batch([base,local],gids,'G2',alt))
   take=bool(len(ci) and guard_accept(mode,gb));idx=ci+int(OFF[l]);values=local[ci].clone();assert len(ci)<=32 and bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all())
   if take:c[idx]=values;accepted+=1;changes+=len(ci)
   rec=dict(step=step,layer=l,offset=offset,selected=j,selection=sb,guard=gb,indices=idx.cpu().tolist(),values=values.cpu().tolist(),accepted=take,scoring_examples=len(sids)*len(targets)+2*len(gids)*len(gb));log.write(json.dumps(rec)+'\n');log.flush();assert torch.equal(s,fixed);torch.cuda.synchronize();elapsed=time.perf_counter()-start
   if elapsed-last_eval>=10 or step in [16,32] or elapsed>=60:
    v=val()
    if v['loss']<best-1e-7:best=v['loss'];beststep=step;save('best_ce.pt',elapsed)
    record(elapsed);save('latest.pt',elapsed);last_eval=elapsed
    if step in [16,32]:save(f'step{step}.pt',elapsed)
   if elapsed>=60:break
  save('last.pt',time.perf_counter()-start)
 loop=time.perf_counter()-start;np.savez_compressed(out/'gradients.npz',**gradients);np.savez_compressed(out/'first_step.npz',**first_arrays)
 result=dict(status='complete',seed=seed,mode=mode,steps=step,accepted=accepted,changes=changes,scoring_examples=score_examples,loop_seconds=loop,preparation_seconds=prep,parent_validation=cp['validation'],final_validation=v,best_step=beststep,best_validation=torch.load(out/'best_ce.pt',map_location='cpu',weights_only=False)['validation'],step32_validation=torch.load(out/'step32.pt',map_location='cpu',weights_only=False)['validation'] if (out/'step32.pt').exists() else None,step16_validation=torch.load(out/'step16.pt',map_location='cpu',weights_only=False)['validation'] if (out/'step16.pt').exists() else None)
 dump(out/'summary.json',result);print('E148 RUN',seed,mode,'steps',step,'accepted',accepted,'accuracy',v['accuracy'],flush=True)

def numpy_targets(base,q,mode,step):
 costs=[min(-float(a) if b>-1 else float('inf'),float(a) if b<1 else float('inf')) for b,a in zip(base,q)];order=sorted(range(len(base)),key=lambda j:(costs[j],j));dirs=np.array([-1 if (-float(a) if b>-1 else float('inf'))<=(float(a) if b<1 else float('inf')) else 1 for b,a in zip(base,q)],dtype=np.int8)
 def z(ix):
  v=base.copy()
  for j in ix:
   if costs[j]<0:v[j]+=dirs[j]
  return v
 offset=0
 targets=[base.copy()]+[z(order[offset:offset+k]) for k in KS[1:]]
 return targets
@torch.no_grad()
def audit_and_finish(ev,alt,data):
 started=time.perf_counter();rows=[]
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for v in read(R/'input_hashes.json').values():assert sha(R/'inputs'/v['copy'])==v['sha256'] and sha(Path(v['path']))==v['sha256']
 for seed in [0,1,2]:
  parent=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);s=parent['scales'];_,pr=alt.full(parent['codes'].cuda(),s.cuda(),*data[1]);parent_alt=float((pr==data[1][1].cpu().numpy()).mean())
  for mode in MODES:
   out=R/'runs'/f's{seed}'/mode;summary=read(out/'summary.json');c=parent['codes'].clone();es=[dict(first=v['first'].clone(),second=v['second'].clone(),t=v['t']) for v in parent['evidence']];cps={p.stem:torch.load(p,map_location='cpu',weights_only=False) for p in out.glob('*.pt')};steps=[json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()];gr=np.load(out/'gradients.npz');accepted=changes=scoring=0
   def check(step):
    for cp in cps.values():
     if cp['step']==step:
      assert torch.equal(cp['codes'],c) and torch.equal(cp['scales'],s)
      for a,b in zip(es,cp['evidence']):
       assert a['t']==b['t'] and b['objective']=='ce';assert torch.allclose(a['first'],b['first'],atol=1e-9,rtol=1e-5) and torch.allclose(a['second'],b['second'],atol=1e-10,rtol=1e-5)
   check(0)
   for step,r in enumerate(steps,1):
    l=(step-1)%16;assert step==r['step'] and l==r['layer'];base=c[OFF[l]:OFF[l+1]].numpy();assert r['offset']==offset_for(mode,step);targets=numpy_targets(base,gr[f'q{step}'],mode,step);j=reference_select(mode,r['selection']);assert j==r['selected'];expected=targets[j];idx=np.flatnonzero(expected!=base)+OFF[l];assert idx.tolist()==r['indices'] and expected[idx-OFF[l]].tolist()==r['values'];assert np.all(np.abs(expected)<=1) and np.all(np.abs(expected.astype(int)-base.astype(int))<=1)
    gs=r['guard']
    assert len(gs)==(2 if mode=='dual_guard' else 1) if len(idx) else not gs
    take=bool(len(idx) and reference_guard(mode,gs))
    assert take==r['accepted']
    if take:c[idx]=torch.as_tensor(r['values'],dtype=torch.int8);accepted+=1;changes+=len(idx)
    a=es[l];g=torch.from_numpy(gr[f'g{step}']);a['first'].mul_(.9).add_(g,alpha=.1);a['second'].mul_(.99).addcmul_(g,g,value=.01);a['t']+=1;check(step);scoring+=r['scoring_examples']
   gr.close();assert (len(steps),accepted,changes,scoring)==tuple(summary[k] for k in ['steps','accepted','changes','scoring_examples'])
   metrics=read(out/'metrics.json');best=metrics[0]
   for m in metrics[1:]:
    if m['loss']<best['loss']-1e-7:best=m
   assert best['step']==summary['best_step']==cps['best_ce']['step'];assert best['loss']==summary['best_validation']['loss'];assert metrics[-1]['seconds']>=60 and metrics[-1]['step']==len(steps)
   with np.load(out/'first_step.npz') as f:
    r=steps[0]
    for prefix,blocks in [('S',r['selection']),('G',r['guard'])]:
     for bi,block in enumerate(blocks,1):
      name=f'{prefix}{bi}';labels=data[0][1][f[name+'_ids']].cpu().numpy()
      for j in range(len(block['ce'])):assert float(f[f'{name}_loss_{j}'].astype(float).mean())==block['ce'][j] and int((f[f'{name}_pred_{j}']!=labels).sum())==block['errors'][j]
   ls,pr=ev.full(c.cuda(),s.cuda(),*data[1]);v=stats(ls,pr,data[1][1].cpu().numpy());assert v==summary['final_validation'];la,pa=alt.full(c.cuda(),s.cuda(),*data[1]);summary['alternate_validation']=stats(la,pa,data[1][1].cpu().numpy());summary['alternate_parent_accuracy']=parent_alt;rows.append(summary)
 comparisons=[]
 for mode,control in [(m,'primary_guard') for m in MODES[1:]]:
  ds=[]
  for seed in [0,1,2]:
   a=next(r for r in rows if r['seed']==seed and r['mode']==mode);b=next(r for r in rows if r['seed']==seed and r['mode']==control)
   ds.append(dict(seed=seed,accuracy_pp=100*(a['final_validation']['accuracy']-b['final_validation']['accuracy']),parent_pp=100*(a['final_validation']['accuracy']-a['parent_validation']['accuracy']),ce_delta=a['final_validation']['loss']-b['final_validation']['loss'],alternate_pp=100*(a['alternate_validation']['accuracy']-b['alternate_validation']['accuracy']),alternate_parent_pp=100*(a['alternate_validation']['accuracy']-a['alternate_parent_accuracy']),step32_pp=100*(a['step32_validation']['accuracy']-b['step32_validation']['accuracy']) if a['step32_validation'] and b['step32_validation'] else None,step16_pp=100*(a['step16_validation']['accuracy']-b['step16_validation']['accuracy']) if a['step16_validation'] and b['step16_validation'] else None))
  passed=lambda k,p:np.mean([d[k] for d in ds])>=.04-1e-9 and all(d[k]>=-1e-9 for d in ds) and np.mean([d[p] for d in ds])>=-1e-9
  primary=bool(passed('accuracy_pp','parent_pp'));alternate=bool(passed('alternate_pp','alternate_parent_pp'));comparisons.append(dict(mode=mode,control=control,differences=ds,mean_accuracy_pp=float(np.mean([d['accuracy_pp'] for d in ds])),mean_alternate_pp=float(np.mean([d['alternate_pp'] for d in ds])),primary_passed=primary,alternate_passed=alternate,confirmation_candidate=primary and alternate))
 dump(R/'summary.json',dict(status='complete',runs=rows,comparisons=comparisons,test_evaluations=0,adopted=False));dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,runs=6,all_checkpoint_replay=True,ema_and_t_verified=True,candidate_cpu_enumeration=True,selection_guard_verified=True,first_step_example_reduction=True,terminal_validation_remeasured=True,source_input_hashes_verified=True,audit_and_terminal_shape_seconds=time.perf_counter()-started));diagnostic=diagnose_decisions(ev,alt,data);dump(R/'decision_diagnostic.json',diagnostic);write_report(rows,comparisons,diagnostic)
 a=read(R/'INTEGRITY_AUDIT.json');a.update(full_train_decisions_remeasured=True,diagnostic_seconds=diagnostic['seconds']);dump(R/'INTEGRITY_AUDIT.json',a)
 dump(R/'FINAL_STATUS.json',dict(status='complete',runs=6,confirmation_candidates=[r['mode'] for r in comparisons if r['confirmation_candidate']],test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete',runs=6));archive()

@torch.no_grad()
def diagnose_decisions(ev,alt,data):
 started=time.perf_counter();rows=[];labels=data[0][1].cpu().numpy();vy=data[1][1].cpu().numpy();np.save(R/'train_labels.npy',labels);np.save(R/'validation_labels.npy',vy)
 for seed in range(3):
  parent=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False)
  for mode in MODES:
   out=R/'runs'/f's{seed}'/mode;(out/'diagnostic_predictions').mkdir();fold=np.load(out/'partition.npy');assert np.array_equal(fold,partition(seed));c=parent['codes'].clone();s=parent['scales'].cuda();cache={};details=[]
   def evaluate(cc,split):
    key=hashlib.sha256(cc.numpy().tobytes()).hexdigest();ck=(key,split)
    if ck not in cache:
     pp=[]
     for evaluator in [ev,alt]:_,pr=evaluator.full(cc.cuda(),s,*data[0 if split=='train' else 1]);pp.append(pr)
     cache[ck]=np.stack(pp);np.savez_compressed(out/'diagnostic_predictions'/f'{key}-{split}.npz',codes=cc.numpy(),predictions=cache[ck])
    return cache[ck]
   def gain(a,b,y):return [int((q==y).sum()-(p==y).sum()) for p,q in zip(a,b)]
   parent_t=evaluate(c,'train');parent_v=evaluate(c,'validation')
   for r in [json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()]:
    if not r['indices']:continue
    cc=c.clone();cc[r['indices']]=torch.tensor(r['values'],dtype=torch.int8);before=evaluate(c,'train');after=evaluate(cc,'train');g=gain(before,after,labels);groups=[np.bincount(fold,weights=(p!=labels).astype(int),minlength=4).astype(int).tolist() for p in [before[0],after[0]]];assert groups==r['guard'][0]['group_errors'];assert [sum(a) for a in groups]==r['guard'][0]['errors'];assert reference_guard(mode,r['guard'])==r['accepted']
    if mode=='dual_guard':
     assert [int((p!=labels).sum()) for p in [before[1],after[1]]]==r['guard'][1]['errors']
     assert r['accepted']==(g[0]>0 and g[1]>=0)
    record=dict(step=r['step'],accepted=r['accepted'],train_gain=g,group_gain=[a-b for a,b in zip(*groups)],validation_gain=None,validation_transitions=None)
    if r['accepted']:
     assert g[0]>0 and (mode=='primary_guard' or g[1]>=0);bv=evaluate(c,'validation');av=evaluate(cc,'validation');record['validation_gain']=gain(bv,av,vy);record['validation_transitions']=[dict(WC=int(((p!=vy)&(q==vy)).sum()),CW=int(((p==vy)&(q!=vy)).sum())) for p,q in zip(bv,av)];assert all(record['validation_gain'][i]==a['WC']-a['CW'] for i,a in enumerate(record['validation_transitions']));c=cc
    details.append(record)
   last=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert torch.equal(last['codes'],c);tg=gain(parent_t,evaluate(c,'train'),labels);vg=gain(parent_v,evaluate(c,'validation'),vy);accepted=[a for a in details if a['accepted']];rejected=[a for a in details if not a['accepted']]
   for i in [0,1]:assert sum(a['train_gain'][i] for a in accepted)==tg[i] and sum(a['validation_gain'][i] for a in accepted)==vg[i]
   assert int((evaluate(c,'validation')[0]==vy).sum())==last['validation']['n']-last['validation']['errors']
   row=dict(seed=seed,mode=mode,selected=len(details),accepted=len(accepted),rejected_train_improvement=sum(a['train_gain'][0]>0 for a in rejected),accepted_alternate_train_worse=sum(a['train_gain'][1]<0 for a in accepted),validation_improve=sum(a['validation_gain'][0]>0 for a in accepted),validation_equal=sum(a['validation_gain'][0]==0 for a in accepted),validation_worse=sum(a['validation_gain'][0]<0 for a in accepted),train_gain=tg,validation_gain=vg)
   rows.append(row);dump(out/'decision_diagnostic.json',details);dump(R/'RUNNING.json',dict(status='decision_audit',seed=seed,mode=mode,runs_done=len(rows)));print('E148 AUDIT',row,flush=True)
 return dict(runs=rows,seconds=time.perf_counter()-started,all_selected_train_both_shapes=True,all_accepted_validation_both_shapes=True,partition_counts_remeasured=True,accepted_deltas_telescope=True)
def write_report(rows,comparisons,diagnostic):
 a=comparisons[0];aggregates=[];filter_rows=[]
 for mode in MODES:
  dd=[r for r in diagnostic['runs'] if r['mode']==mode];rr=[r for r in rows if r['mode']==mode]
  aggregates.append(dict(mode=mode,steps=sum(r['steps'] for r in rr),accepted=sum(r['accepted'] for r in dd),validation_improve=sum(r['validation_improve'] for r in dd),validation_equal=sum(r['validation_equal'] for r in dd),validation_worse=sum(r['validation_worse'] for r in dd),alternate_train_worse=sum(r['accepted_alternate_train_worse'] for r in dd),train_gain=sum(r['train_gain'][0] for r in dd),validation_gain=sum(r['validation_gain'][0] for r in dd)))
 for seed in range(3):
  dd=read(R/'runs'/f's{seed}'/'primary_guard'/'decision_diagnostic.json');accepted=[r for r in dd if r['accepted']];removed=[r for r in accepted if r['train_gain'][1]<0]
  filter_rows.append(dict(seed=seed,accepted=len(accepted),would_remove=len(removed),remove_validation_improve=sum(r['validation_gain'][0]>0 for r in removed),remove_validation_equal=sum(r['validation_gain'][0]==0 for r in removed),remove_validation_worse=sum(r['validation_gain'][0]<0 for r in removed),removed_validation_gain=sum(r['validation_gain'][0] for r in removed)))
 dump(R/'aggregate.json',dict(aggregate=aggregates,control_same_candidates_filter=filter_rows))
 lines=['# E148：推論形状に頑健な全train精度採否','','元E132/E133の3親×2方式×各60秒。CE感度生成・統計carry・S8192精度選択を固定。primary_guardは全train50000をchunk256で評価して厳密改善、dual_guardはさらにchunk8192で非悪化を要求する。追加評価は時計内。検証は採否に使わない。','','|seed|終端差pp|別形状差pp|固定16試行差pp|固定32試行差pp|','|---:|---:|---:|---:|---:|']
 for d in a['differences']:
  ff=lambda k:'未到達' if d[k] is None else f"{d[k]:+.4f}"
  lines.append(f"|{d['seed']}|{ff('accuracy_pp')}|{ff('alternate_pp')}|{ff('step16_pp')}|{ff('step32_pp')}|")
 lines += ['',f"終端平均差 {a['mean_accuracy_pp']:+.4f}pp、別形状 {a['mean_alternate_pp']:+.4f}pp。事前確認基準：{a['confirmation_candidate']}。",'','|seed|方式|終端精度%|終端CE|固定32精度%|試行|採択|時計秒|CE-best精度%|','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  f=lambda k:'未到達' if r[k] is None else f"{100*r[k]['accuracy']:.2f}"
  lines.append(f"|{r['seed']}|{r['mode']}|{f('final_validation')}|{r['final_validation']['loss']:.8f}|{f('step32_validation')}|{r['steps']}|{r['accepted']}|{r['loop_seconds']:.2f}|{f('best_validation')}|")
 lines += ['','|方式|総試行|採択|検証改善/同数/悪化|別形状train悪化|train正解差合計|検証正解差合計|','|---|---:|---:|---|---:|---:|---:|']
 for r in aggregates:lines.append(f"|{r['mode']}|{r['steps']}|{r['accepted']}|{r['validation_improve']}/{r['validation_equal']}/{r['validation_worse']}|{r['alternate_train_worse']}|{r['train_gain']:+d}|{r['validation_gain']:+d}|")
 lines += ['','## 同一対照候補への追加条件（記述診断）','','|seed|対照採択|追加条件で除外|除外の検証改善/同数/悪化|除外候補の検証正解差合計|','|---:|---:|---:|---|---:|']
 for r in filter_rows:lines.append(f"|{r['seed']}|{r['accepted']}|{r['would_remove']}|{r['remove_validation_improve']}/{r['remove_validation_equal']}/{r['remove_validation_worse']}|{r['removed_validation_gain']:+d}|")
 lines += ['','対照の採択候補に後付けで条件を当てた記述値。除外後の学習軌跡を再現する値ではない。異なる軌跡の採択悪化率を条件の純粋な効果としない。','','再現基準は対照比平均+.04pp以上・全seed非悪化・親比平均非悪化が主256/別8192双方で成立。CE改善は必須でない。固定16/32試行とCE-bestは副比較。既使用3親、短期、検証5000例の探索であり最終採用はしない。両形状をtrain採否に使うため別形状検証は独立手法確認ではなく数値頑健性の補助。2形状の条件だけで全形状の頑健性を保証しない。','','同じ親コード/scale/EMA/t、同じ抽出1485000+seedと方向1486000+seed、k0/1/2/4/8/16/32、radius.01。全層CE engine同値とCUDA graph/eager/EMA復元を事前監査。構築/初回監査/初期保存は時計外で費用別記、通常提案/選択/採否/検証/記録は時計内。各60秒を超える最初の試行境界で終了。全checkpoint/CPU候補/EMA/t/両形状train再測定/全採択検証/望遠和/hash/ZIPを監査。testとdiagnostic分割は未使用。']
 if not a['confirmation_candidate']:
  lines += ['','## 次の実験案','','E149案：軽い平行移動を用いた候補生成を、通常trainからの生成と比較する。提案用Pだけを変え、選択Sと全train採否を元画像の精度判定に固定する。感度が元画像の個別境界に偏る問題に介入する。変換は元28×28画像に適用してから既存特徴変換を行い、親/抽出/方向/固定時間と固定試行数を揃える。変換仕様を結果取得前に固定する。E148の採否条件とは併用しない。まだ実行していない。']
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E148_推論形状に頑健な精度採否.md').write_text(body)
def archive():
 report=HERE.parent/'doc/TDT-v6.0_E148_推論形状に頑健な精度採否.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E148_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E148 COMPLETE, archive verified',flush=True)
@torch.no_grad()
def main():
 freeze();setup(0);t=time.perf_counter();data=datasets();ev=Evaluator(256);alt=Evaluator(8192);dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_evaluator_seconds=time.perf_counter()-t))
 for seed in [0,1,2]:
  cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);order=MODES[seed%2:]+MODES[:seed%2]
  for mode in order:
   dump(R/'RUNNING.json',dict(status='preflight',seed=seed,mode=mode,pid=os.getpid()));t=time.perf_counter();pool=torch.cuda.graph_pool_handle();es=[MarginMomentEngine(l,batch=8192,radius=.01,activation='relu',pool=pool,objective='ce') for l in range(16)];a=preflight(es,cp,data);a['preparation_and_audit_seconds']=time.perf_counter()-t;dump(R/f'PREFLIGHT-s{seed}-{mode}.json',a);train(seed,mode,cp,es,ev,alt,data);del es;gc.collect();torch.cuda.empty_cache()
 dump(R/'RUNNING.json',dict(status='final_audit',pid=os.getpid()));audit_and_finish(ev,alt,data)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
