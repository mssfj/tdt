"""E144 batch versus full-train accuracy decisions."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump,checkpoint
from moment_vector_engine import MomentVectorEngine
from diagnose_v60_e127 import Evaluator,stats
from diagnose_v60_e134 import ranked
from forward_coordinate_engine_v2 import KS
R=HERE/'results/e144-v60-20260926'
MODES=['full_guard','quarters_guard']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def select_index(mode,blocks):return int(np.argmin(blocks[0]['errors']))
def guard_accept(mode,blocks):
 if not blocks or blocks[0]['errors'][1]>=blocks[0]['errors'][0]:return False
 if mode=='full_guard':return True
 g=np.asarray(blocks[0]['group_errors'][0])-np.asarray(blocks[0]['group_errors'][1])
 if mode=='halves_guard':g=g.reshape(2,2).sum(axis=1)
 return bool(np.all(g>=0))
def reference_select(mode,blocks):return min(range(len(blocks[0]['errors'])),key=lambda j:(blocks[0]['errors'][j],j))
def reference_guard(mode,blocks):
 if not blocks:return False
 b=blocks[0]
 if b['errors'][1]>=b['errors'][0]:return False
 gains=[a-z for a,z in zip(*b['group_errors'])]
 if mode=='full_guard':return True
 groups=[gains[:2],gains[2:]] if mode=='halves_guard' else [[g] for g in gains]
 return all(sum(g)>=0 for g in groups)
def partition(seed):
 ids=np.random.default_rng(1447000+seed).permutation(50000);fold=np.empty(50000,dtype=np.int8);fold[ids]=np.repeat(np.arange(4),12500);return fold
def cpu_audit():
 rng=np.random.default_rng(1430000)
 for _ in range(3000):
  group=rng.integers(0,10,(2,4)).tolist();blocks=[dict(errors=[sum(g) for g in group],group_errors=group)]
  for mode in MODES:assert guard_accept(mode,blocks)==reference_guard(mode,blocks)
 for seed in range(6):assert np.array_equal(np.bincount(partition(seed)),[12500]*4)
 cases=[([2,2,2,2],[1,3,1,2],True,True,False),([2,2,2,2],[0,1,3,3],True,False,False),([2,2,2,2],[2,2,1,2],True,True,True),([2,2,2,2],[2,2,2,2],False,False,False)]
 for before,after,*expected in cases:
  blocks=[dict(errors=[sum(before),sum(after)],group_errors=[before,after])]
  assert [guard_accept(m,blocks) for m in MODES]==[expected[0],expected[2]]
 return dict(passed=True,cases=6000,edge_cases=4,balanced_partitions=True)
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
 shutil.copy2(HERE/'E144_PARTITION_REPLICATION_PROTOCOL.md',src)
 old=HERE/'results/e134-v60-20260925';assert read(old/'INTEGRITY_AUDIT.json')['passed'];refs=read(old/'input_hashes.json')
 for v in refs.values():
  p=old/'inputs'/v['copy'];assert sha(p)==v['sha256'];assert sha(Path(v['path']))==v['sha256'];shutil.copy2(p,inp/v['copy'])
 for n in ['moment_vector_engine.py','forward_coordinate_engine_v2.py','experiment_v59.py','diagnose_v60_e127.py']:
  assert sha(HERE/n)==read(old/'source_hashes.json')[n]
 previous=HERE/'results/e143-v60-20260926';assert read(previous/'FINAL_STATUS.json')['confirmation_candidates']==['quarters_guard'];assert read(previous/'INTEGRITY_AUDIT.json')['passed'];assert sha(HERE/'train_v60_e143.py')==read(previous/'source_hashes.json')['train_v60_e143.py']
 oldtree=ast.parse((HERE/'train_v60_e143.py').read_text());newtree=ast.parse(Path(__file__).read_text())
 for name in ['select_index','guard_accept','reference_select','reference_guard','numpy_targets']:
  a=next(n for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name==name);b=next(n for n in newtree.body if isinstance(n,ast.FunctionDef) and n.name==name);assert ast.dump(a)==ast.dump(b)
 dump(R/'RULE_IDENTITY_AUDIT.json',dict(passed=True,source_sha256=sha(HERE/'train_v60_e143.py'),unchanged_functions=['select_index','guard_accept','reference_select','reference_guard','numpy_targets']))
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()});dump(R/'CPU_AUDIT.json',cpu_audit())

def restore(es,cp):
 for e,v in zip(es,cp['evidence']):
  e.first.copy_(v['first']);e.second.copy_(v['second']);e.t=v['t'];assert torch.equal(e.first.cpu(),v['first']) and torch.equal(e.second.cpu(),v['second']) and e.t==v['t']
@torch.no_grad()
def preflight(es,cp,data):
 c,s=cp['codes'].cuda(),cp['scales'].cuda();x,y=data[0];rng=np.random.default_rng(1431000);expected=[];restore(es,cp)
 for e in es:
  e.load(c,s,x[:8192],y[:8192],rng);a,g=e.run();expected.append((a.cpu().clone(),g.cpu().clone()))
 for l in list(range(16))+list(reversed(range(16))):
  e=es[l];e.graph.replay();a,g=expected[l];assert torch.equal(a,e.output.cpu()) and torch.equal(g,e.gradient.cpu())
 for l,e in enumerate(es):
  e.propose(c,s,x[:8192],y[:8192],rng);v=cp['evidence'][l];g=e.gradient.cpu().double();m=.9*v['first'].double()+.1*g;vv=.99*v['second'].double()+.01*g*g
  assert torch.allclose(e.first.cpu().double(),m,atol=1e-9,rtol=1e-5) and torch.allclose(e.second.cpu().double(),vv,atol=1e-10,rtol=1e-5);assert e.t==v['t']+1
 restore(es,cp)
 return dict(passed=True,graph_eager_forward_reverse=True,ema_numpy_equivalent_fp64_verified=True,statistics_restored=True)
@torch.no_grad()
def train(seed,mode,cp,es,ev,data):
 out=R/'runs'/f'u{seed}'/mode;out.mkdir(parents=True);prep=time.perf_counter();restore(es,cp);c,s=cp['codes'].cuda(),cp['scales'].cuda();fixed=s.clone();x,y=data[0];dr=np.random.default_rng(1445000+seed);vr=np.random.default_rng(1436000+seed//2)
 fold=partition(seed);np.save(out/'partition.npy',fold)
 cfg=dict(seed=seed,parent_seed=seed//2,replicate=seed%2,partition_seed=1447000+seed,direction_seed=1436000+seed//2,mode=mode,seconds=60,proposal_batch=8192,scoring_chunk=256,data_seed=1445000+seed,statistics='carry',primary='terminal_accuracy',test_evaluations=0);dump(out/'config.json',cfg)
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
   def score_batch(zs,ids,name):
    nonlocal score_examples
    ce=[];errors=[];group_errors=[]
    for j,z in enumerate(zs):
     cc=c.clone();cc[OFF[l]:OFF[l+1]]=z;ls,pr=ev.full(cc,s,x[ids],y[ids]);ce.append(float(ls.astype(float).mean()));errors.append(int((pr!=y[ids].cpu().numpy()).sum()));score_examples+=len(ids)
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
 dump(out/'summary.json',result);print('E144 RUN',seed,mode,'steps',step,'accepted',accepted,'accuracy',v['accuracy'],flush=True)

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
 for seed in range(6):
  parent=torch.load(R/'inputs'/f's{seed//2}.pt',map_location='cpu',weights_only=False);s=parent['scales'];_,pr=alt.full(parent['codes'].cuda(),s.cuda(),*data[1]);parent_alt=float((pr==data[1][1].cpu().numpy()).mean())
  for mode in MODES:
   out=R/'runs'/f'u{seed}'/mode;summary=read(out/'summary.json');c=parent['codes'].clone();es=[dict(first=v['first'].clone(),second=v['second'].clone(),t=v['t']) for v in parent['evidence']];cps={p.stem:torch.load(p,map_location='cpu',weights_only=False) for p in out.glob('*.pt')};steps=[json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()];gr=np.load(out/'gradients.npz');accepted=changes=scoring=0
   def check(step):
    for cp in cps.values():
     if cp['step']==step:
      assert torch.equal(cp['codes'],c) and torch.equal(cp['scales'],s)
      for a,b in zip(es,cp['evidence']):
       assert a['t']==b['t'];assert torch.allclose(a['first'],b['first'],atol=1e-9,rtol=1e-5) and torch.allclose(a['second'],b['second'],atol=1e-10,rtol=1e-5)
   check(0)
   for step,r in enumerate(steps,1):
    l=(step-1)%16;assert step==r['step'] and l==r['layer'];base=c[OFF[l]:OFF[l+1]].numpy();assert r['offset']==offset_for(mode,step);targets=numpy_targets(base,gr[f'q{step}'],mode,step);j=reference_select(mode,r['selection']);assert j==r['selected'];expected=targets[j];idx=np.flatnonzero(expected!=base)+OFF[l];assert idx.tolist()==r['indices'] and expected[idx-OFF[l]].tolist()==r['values'];assert np.all(np.abs(expected)<=1) and np.all(np.abs(expected.astype(int)-base.astype(int))<=1)
    gs=r['guard']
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
 for mode,control in [(m,'full_guard') for m in MODES[1:]]:
  ds=[]
  for seed in range(6):
   a=next(r for r in rows if r['seed']==seed and r['mode']==mode);b=next(r for r in rows if r['seed']==seed and r['mode']==control)
   ds.append(dict(seed=seed,accuracy_pp=100*(a['final_validation']['accuracy']-b['final_validation']['accuracy']),parent_pp=100*(a['final_validation']['accuracy']-a['parent_validation']['accuracy']),ce_delta=a['final_validation']['loss']-b['final_validation']['loss'],alternate_pp=100*(a['alternate_validation']['accuracy']-b['alternate_validation']['accuracy']),alternate_parent_pp=100*(a['alternate_validation']['accuracy']-a['alternate_parent_accuracy']),step32_pp=100*(a['step32_validation']['accuracy']-b['step32_validation']['accuracy']) if a['step32_validation'] and b['step32_validation'] else None,step16_pp=100*(a['step16_validation']['accuracy']-b['step16_validation']['accuracy']) if a['step16_validation'] and b['step16_validation'] else None))
  passed=lambda k,p:np.mean([d[k] for d in ds])>=.04-1e-9 and all(d[k]>=-1e-9 for d in ds) and np.mean([d[p] for d in ds])>=-1e-9
  primary=bool(passed('accuracy_pp','parent_pp'));alternate=bool(passed('alternate_pp','alternate_parent_pp'));comparisons.append(dict(mode=mode,control=control,differences=ds,mean_accuracy_pp=float(np.mean([d['accuracy_pp'] for d in ds])),mean_alternate_pp=float(np.mean([d['alternate_pp'] for d in ds])),primary_passed=primary,alternate_passed=alternate,confirmation_candidate=primary and alternate))
 dump(R/'summary.json',dict(status='complete',runs=rows,comparisons=comparisons,test_evaluations=0,adopted=False));dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,runs=12,all_checkpoint_replay=True,ema_and_t_verified=True,candidate_cpu_enumeration=True,selection_guard_verified=True,first_step_example_reduction=True,terminal_validation_remeasured=True,source_input_hashes_verified=True,audit_and_terminal_shape_seconds=time.perf_counter()-started));diagnostic=diagnose_decisions(ev,alt,data);dump(R/'decision_diagnostic.json',diagnostic);write_report(rows,comparisons,diagnostic)
 a=read(R/'INTEGRITY_AUDIT.json');a.update(full_train_decisions_remeasured=True,diagnostic_seconds=diagnostic['seconds']);dump(R/'INTEGRITY_AUDIT.json',a)
 dump(R/'FINAL_STATUS.json',dict(status='complete',runs=12,confirmation_candidates=[r['mode'] for r in comparisons if r['confirmation_candidate']],test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete',runs=12));archive()

@torch.no_grad()
def diagnose_decisions(ev,alt,data):
 started=time.perf_counter();rows=[];labels=data[0][1].cpu().numpy();vy=data[1][1].cpu().numpy();np.save(R/'train_labels.npy',labels);np.save(R/'validation_labels.npy',vy)
 for seed in range(6):
  parent=torch.load(R/'inputs'/f's{seed//2}.pt',map_location='cpu',weights_only=False)
  for mode in MODES:
   out=R/'runs'/f'u{seed}'/mode;(out/'diagnostic_predictions').mkdir();fold=np.load(out/'partition.npy');assert np.array_equal(fold,partition(seed));c=parent['codes'].clone();s=parent['scales'].cuda();cache={};details=[]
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
    record=dict(step=r['step'],accepted=r['accepted'],train_gain=g,group_gain=[a-b for a,b in zip(*groups)],validation_gain=None,validation_transitions=None)
    if r['accepted']:
     assert g[0]>0;bv=evaluate(c,'validation');av=evaluate(cc,'validation');record['validation_gain']=gain(bv,av,vy);record['validation_transitions']=[dict(WC=int(((p!=vy)&(q==vy)).sum()),CW=int(((p==vy)&(q!=vy)).sum())) for p,q in zip(bv,av)];assert all(record['validation_gain'][i]==a['WC']-a['CW'] for i,a in enumerate(record['validation_transitions']));c=cc
    details.append(record)
   last=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert torch.equal(last['codes'],c);tg=gain(parent_t,evaluate(c,'train'),labels);vg=gain(parent_v,evaluate(c,'validation'),vy);accepted=[a for a in details if a['accepted']];rejected=[a for a in details if not a['accepted']]
   for i in [0,1]:assert sum(a['train_gain'][i] for a in accepted)==tg[i] and sum(a['validation_gain'][i] for a in accepted)==vg[i]
   assert int((evaluate(c,'validation')[0]==vy).sum())==last['validation']['n']-last['validation']['errors']
   row=dict(seed=seed,mode=mode,selected=len(details),accepted=len(accepted),rejected_train_improvement=sum(a['train_gain'][0]>0 for a in rejected),accepted_alternate_train_worse=sum(a['train_gain'][1]<0 for a in accepted),validation_improve=sum(a['validation_gain'][0]>0 for a in accepted),validation_equal=sum(a['validation_gain'][0]==0 for a in accepted),validation_worse=sum(a['validation_gain'][0]<0 for a in accepted),train_gain=tg,validation_gain=vg)
   rows.append(row);dump(out/'decision_diagnostic.json',details);dump(R/'RUNNING.json',dict(status='decision_audit',seed=seed,mode=mode,runs_done=len(rows)));print('E144 AUDIT',row,flush=True)
 return dict(runs=rows,seconds=time.perf_counter()-started,all_selected_train_both_shapes=True,all_accepted_validation_both_shapes=True,partition_counts_remeasured=True,accepted_deltas_telescope=True)
def write_report(rows,comparisons,diagnostic):
 a=comparisons[0];lines=['# E144：4分割非悪化採否の抽出順・分割再現確認','','元の親3seed×新しい抽出順/分割2組、対照full_guardとquarters_guard各60秒、計12run。E143発見結果と別集計。6独立初期化ではなく3親の各2反復。全train改善>0、候補選択・生成は共通、4分割条件は全4部分の精度非悪化を追加。E143の採否規則は変更しない。','','|unit|親seed|反復|対照精度%|4分割精度%|差pp|別形状差pp|親比pp|step16差pp|step32差pp|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for d in a['differences']:
  u=d['seed'];c=next(r for r in rows if r['seed']==u and r['mode']=='full_guard');q=next(r for r in rows if r['seed']==u and r['mode']=='quarters_guard');f=lambda x:'未到達' if x is None else f'{x:+.3f}'
  lines.append(f"|{u}|{u//2}|{u%2}|{100*c['final_validation']['accuracy']:.2f}|{100*q['final_validation']['accuracy']:.2f}|{d['accuracy_pp']:+.3f}|{d['alternate_pp']:+.3f}|{d['parent_pp']:+.3f}|{f(d['step16_pp'])}|{f(d['step32_pp'])}|")
 lines += ['',f"平均対照差 {a['mean_accuracy_pp']:+.4f}pp、別形状 {a['mean_alternate_pp']:+.4f}pp。主基準通過={a['primary_passed']}、別形状基準通過={a['alternate_passed']}、再現基準通過={a['confirmation_candidate']}。",'','|親seed|2反復平均差pp|別形状平均差pp|','|---:|---:|---:|']
 for seed in range(3):
  ds=[d for d in a['differences'] if d['seed']//2==seed];lines.append(f"|{seed}|{np.mean([d['accuracy_pp'] for d in ds]):+.4f}|{np.mean([d['alternate_pp'] for d in ds]):+.4f}|")
 lines+=['','|unit|方式|試行|採択|時計秒|終端CE|CE-best精度%|','|---:|---|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f"|{r['seed']}|{r['mode']}|{r['steps']}|{r['accepted']}|{r['loop_seconds']:.2f}|{r['final_validation']['loss']:.8f}|{100*r['best_validation']['accuracy']:.2f}|")
 lines+=['','|unit|方式|採択|検証改善/同数/悪化|棄却train改善|親→終端train正解差(主/別)|親→終端検証正解差(主/別)|','|---:|---|---:|---|---:|---|---|']
 for r in diagnostic['runs']:lines.append(f"|{r['seed']}|{r['mode']}|{r['accepted']}|{r['validation_improve']}/{r['validation_equal']}/{r['validation_worse']}|{r['rejected_train_improvement']}|{r['train_gain']}|{r['validation_gain']}|")
 lines+=['','unit=2*親seed+反復。抽出乱数1445000+unit、固定4分割1447000+unit（各12500例）。摂動方向の乱数1436000+親seedはE143と共通。対照と候補はunitごとに同じ乱数・親・分割を使う。採否分岐後の候補は異なる。抽出順と分割を同時変更するため両要因の寄与を個別には識別しない。','','主判定は固定60秒終端精度。追加6組平均対照差+.04pp以上、全6組非悪化、親比平均非悪化が主256/別8192双方で成立すれば再現基準通過。E143と合算して基準通過にしない。固定16/32試行は副比較、CE-bestは別記し主判定に使わない。最終採用・長期開始ではない。','','全checkpointコード/EMA/t、CPU候補/採否、初回例別集計、終端再評価、全選択候補train両形状/群別集計、全採択候補検証両形状、採択差望遠和、分割再生成、入力/ソースhash、E143との採否関数一致、ZIPを監査。検証は採否に使わず、公式test/diagnostic未使用。親は既使用3個、train分割は独立holdoutではない。準備と監査時計外、通常計算/記録/検証は時計内。']
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E144_4分割採否の抽出順分割再現性.md').write_text(body)
def archive():
 report=HERE.parent/'doc/TDT-v6.0_E144_4分割採否の抽出順分割再現性.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E144_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E144 COMPLETE, archive verified',flush=True)
@torch.no_grad()
def main():
 freeze();setup(0);t=time.perf_counter();data=datasets();ev=Evaluator(256);alt=Evaluator(8192);dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_evaluator_seconds=time.perf_counter()-t))
 for seed in range(6):
  dump(R/'RUNNING.json',dict(status='preflight',seed=seed,pid=os.getpid()));t=time.perf_counter();pool=torch.cuda.graph_pool_handle();es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in range(16)];cp=torch.load(R/'inputs'/f's{seed//2}.pt',map_location='cpu',weights_only=False);a=preflight(es,cp,data);a['preparation_and_audit_seconds']=time.perf_counter()-t;dump(R/f'SEED_PREFLIGHT-s{seed}.json',a)
  order=MODES[seed%2:]+MODES[:seed%2]
  for mode in order:train(seed,mode,cp,es,ev,data)
  del es;gc.collect();torch.cuda.empty_cache()
 dump(R/'RUNNING.json',dict(status='final_audit',pid=os.getpid()));audit_and_finish(ev,alt,data)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
