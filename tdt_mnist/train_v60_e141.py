"""E141 batch versus full-train accuracy decisions."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump,checkpoint
from moment_vector_engine import MomentVectorEngine
from diagnose_v60_e127 import Evaluator,stats
from diagnose_v60_e134 import ranked
from forward_coordinate_engine_v2 import KS
R=HERE/'results/e141-v60-20260926'
MODES=['batch_accuracy','full_guard','full_accuracy']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def select_index(mode,blocks):return int(np.argmin(blocks[0]['errors']))
def guard_accept(mode,blocks):return bool(blocks and blocks[0]['errors'][1]<blocks[0]['errors'][0])
def reference_select(mode,blocks):return min(range(len(blocks[0]['errors'])),key=lambda j:(blocks[0]['errors'][j],j))
def cpu_audit():
 rng=np.random.default_rng(1410000)
 for _ in range(1000):
  blocks=[dict(errors=rng.integers(0,6,7).tolist())]
  for mode in MODES:
   assert select_index(mode,blocks)==reference_select(mode,blocks)
   assert guard_accept(mode,blocks)==(blocks[0]['errors'][1]<blocks[0]['errors'][0])
 return dict(passed=True,cases=3000)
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
 shutil.copy2(HERE/'E141_FULL_TRAIN_ACCURACY_PROTOCOL.md',src)
 old=HERE/'results/e134-v60-20260925';assert read(old/'INTEGRITY_AUDIT.json')['passed'];refs=read(old/'input_hashes.json')
 for v in refs.values():
  p=old/'inputs'/v['copy'];assert sha(p)==v['sha256'];assert sha(Path(v['path']))==v['sha256'];shutil.copy2(p,inp/v['copy'])
 for n in ['moment_vector_engine.py','forward_coordinate_engine_v2.py','experiment_v59.py','diagnose_v60_e127.py']:
  assert sha(HERE/n)==read(old/'source_hashes.json')[n]
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()});dump(R/'CPU_AUDIT.json',cpu_audit())

def restore(es,cp):
 for e,v in zip(es,cp['evidence']):
  e.first.copy_(v['first']);e.second.copy_(v['second']);e.t=v['t'];assert torch.equal(e.first.cpu(),v['first']) and torch.equal(e.second.cpu(),v['second']) and e.t==v['t']
@torch.no_grad()
def preflight(es,cp,data):
 c,s=cp['codes'].cuda(),cp['scales'].cuda();x,y=data[0];rng=np.random.default_rng(1411000);expected=[];restore(es,cp)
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
 out=R/'runs'/f's{seed}'/mode;out.mkdir(parents=True);prep=time.perf_counter();restore(es,cp);c,s=cp['codes'].cuda(),cp['scales'].cuda();fixed=s.clone();x,y=data[0];dr=np.random.default_rng(1415000+seed);vr=np.random.default_rng(1416000+seed)
 cfg=dict(seed=seed,mode=mode,seconds=60,proposal_batch=8192,scoring_chunk=256,data_seed=1415000+seed,statistics='carry',primary='terminal_accuracy',test_evaluations=0);dump(out/'config.json',cfg)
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
    ce=[];errors=[]
    for j,z in enumerate(zs):
     cc=c.clone();cc[OFF[l]:OFF[l+1]]=z;ls,pr=ev.full(cc,s,x[ids],y[ids]);ce.append(float(ls.astype(float).mean()));errors.append(int((pr!=y[ids].cpu().numpy()).sum()));score_examples+=len(ids)
     if step==1:first_arrays[f'{name}_loss_{j}']=ls;first_arrays[f'{name}_pred_{j}']=pr
    if step==1:first_arrays[f'{name}_ids']=ids.copy()
    return dict(ce=ce,errors=errors)
   sids=np.arange(len(x)) if mode=='full_accuracy' else si
   gids=np.arange(len(x)) if mode in ['full_guard','full_accuracy'] else gi
   sb=[score_batch(targets,sids,'S1')]
   j=select_index(mode,sb);assert j==reference_select(mode,sb);local=targets[j];ci=torch.nonzero(local!=base).flatten();gb=[]
   if len(ci):
    gb=[{k:[v[0],v[j]] for k,v in sb[0].items()}] if mode=='full_accuracy' else [score_batch([base,local],gids,'G1')]
   take=bool(len(ci) and guard_accept(mode,gb));idx=ci+int(OFF[l]);values=local[ci].clone();assert len(ci)<=32 and bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all())
   if take:c[idx]=values;accepted+=1;changes+=len(ci)
   rec=dict(step=step,layer=l,offset=offset,selected=j,selection=sb,guard=gb,indices=idx.cpu().tolist(),values=values.cpu().tolist(),accepted=take,scoring_examples=len(sids)*len(targets)+(0 if mode=='full_accuracy' else 2*len(gids)*len(gb)));log.write(json.dumps(rec)+'\n');log.flush();assert torch.equal(s,fixed);torch.cuda.synchronize();elapsed=time.perf_counter()-start
   if elapsed-last_eval>=10 or step in [16,32] or elapsed>=60:
    v=val()
    if v['loss']<best-1e-7:best=v['loss'];beststep=step;save('best_ce.pt',elapsed)
    record(elapsed);save('latest.pt',elapsed);last_eval=elapsed
    if step in [16,32]:save(f'step{step}.pt',elapsed)
   if elapsed>=60:break
  save('last.pt',time.perf_counter()-start)
 loop=time.perf_counter()-start;np.savez_compressed(out/'gradients.npz',**gradients);np.savez_compressed(out/'first_step.npz',**first_arrays)
 result=dict(status='complete',seed=seed,mode=mode,steps=step,accepted=accepted,changes=changes,scoring_examples=score_examples,loop_seconds=loop,preparation_seconds=prep,parent_validation=cp['validation'],final_validation=v,best_step=beststep,best_validation=torch.load(out/'best_ce.pt',map_location='cpu',weights_only=False)['validation'],step32_validation=torch.load(out/'step32.pt',map_location='cpu',weights_only=False)['validation'] if (out/'step32.pt').exists() else None,step16_validation=torch.load(out/'step16.pt',map_location='cpu',weights_only=False)['validation'] if (out/'step16.pt').exists() else None)
 dump(out/'summary.json',result);print('E141 RUN',seed,mode,'steps',step,'accepted',accepted,'accuracy',v['accuracy'],flush=True)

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
       assert a['t']==b['t'];assert torch.allclose(a['first'],b['first'],atol=1e-9,rtol=1e-5) and torch.allclose(a['second'],b['second'],atol=1e-10,rtol=1e-5)
   check(0)
   for step,r in enumerate(steps,1):
    l=(step-1)%16;assert step==r['step'] and l==r['layer'];base=c[OFF[l]:OFF[l+1]].numpy();assert r['offset']==offset_for(mode,step);targets=numpy_targets(base,gr[f'q{step}'],mode,step);j=reference_select(mode,r['selection']);assert j==r['selected'];expected=targets[j];idx=np.flatnonzero(expected!=base)+OFF[l];assert idx.tolist()==r['indices'] and expected[idx-OFF[l]].tolist()==r['values'];assert np.all(np.abs(expected)<=1) and np.all(np.abs(expected.astype(int)-base.astype(int))<=1)
    gs=r['guard']
    take=bool(len(idx) and gs and gs[0]['errors'][1]<gs[0]['errors'][0])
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
      if prefix=='G' and mode=='full_accuracy':continue
      name=f'{prefix}{bi}';labels=data[0][1][f[name+'_ids']].cpu().numpy()
      for j in range(len(block['ce'])):assert float(f[f'{name}_loss_{j}'].astype(float).mean())==block['ce'][j] and int((f[f'{name}_pred_{j}']!=labels).sum())==block['errors'][j]
   ls,pr=ev.full(c.cuda(),s.cuda(),*data[1]);v=stats(ls,pr,data[1][1].cpu().numpy());assert v==summary['final_validation'];la,pa=alt.full(c.cuda(),s.cuda(),*data[1]);summary['alternate_validation']=stats(la,pa,data[1][1].cpu().numpy());summary['alternate_parent_accuracy']=parent_alt;rows.append(summary)
 comparisons=[]
 for mode,control in [(m,'batch_accuracy') for m in MODES[1:]]:
  ds=[]
  for seed in [0,1,2]:
   a=next(r for r in rows if r['seed']==seed and r['mode']==mode);b=next(r for r in rows if r['seed']==seed and r['mode']==control)
   ds.append(dict(seed=seed,accuracy_pp=100*(a['final_validation']['accuracy']-b['final_validation']['accuracy']),parent_pp=100*(a['final_validation']['accuracy']-a['parent_validation']['accuracy']),ce_delta=a['final_validation']['loss']-b['final_validation']['loss'],alternate_pp=100*(a['alternate_validation']['accuracy']-b['alternate_validation']['accuracy']),alternate_parent_pp=100*(a['alternate_validation']['accuracy']-a['alternate_parent_accuracy']),step32_pp=100*(a['step32_validation']['accuracy']-b['step32_validation']['accuracy']) if a['step32_validation'] and b['step32_validation'] else None,step16_pp=100*(a['step16_validation']['accuracy']-b['step16_validation']['accuracy']) if a['step16_validation'] and b['step16_validation'] else None))
  passed=lambda k,p:np.mean([d[k] for d in ds])>=.04-1e-9 and all(d[k]>=-1e-9 for d in ds) and np.mean([d[p] for d in ds])>=-1e-9
  primary=bool(passed('accuracy_pp','parent_pp'));alternate=bool(passed('alternate_pp','alternate_parent_pp'));comparisons.append(dict(mode=mode,control=control,differences=ds,mean_accuracy_pp=float(np.mean([d['accuracy_pp'] for d in ds])),mean_alternate_pp=float(np.mean([d['alternate_pp'] for d in ds])),primary_passed=primary,alternate_passed=alternate,confirmation_candidate=primary and alternate))
 dump(R/'summary.json',dict(status='complete',runs=rows,comparisons=comparisons,test_evaluations=0,adopted=False));dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,runs=9,all_checkpoint_replay=True,ema_and_t_verified=True,candidate_cpu_enumeration=True,selection_guard_verified=True,first_step_example_reduction=True,terminal_validation_remeasured=True,source_input_hashes_verified=True,audit_and_terminal_shape_seconds=time.perf_counter()-started));diagnostic=diagnose_decisions(ev,alt,data);dump(R/'decision_diagnostic.json',diagnostic);write_report(rows,comparisons,diagnostic)
 a=read(R/'INTEGRITY_AUDIT.json');a.update(full_train_decisions_remeasured=True,diagnostic_seconds=diagnostic['seconds']);dump(R/'INTEGRITY_AUDIT.json',a)
 dump(R/'FINAL_STATUS.json',dict(status='complete',runs=9,confirmation_candidates=[r['mode'] for r in comparisons if r['confirmation_candidate']],test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete',runs=9));archive()

@torch.no_grad()
def diagnose_decisions(ev,alt,data):
 rows=[];x,y=data[0];labels=y.cpu().numpy();np.save(R/'train_labels.npy',labels);started=time.perf_counter()
 for seed in [0,1,2]:
  parent=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False)
  for mode in MODES:
   out=R/'runs'/f's{seed}'/mode;(out/'train_evaluations').mkdir();c=parent['codes'].clone();s=parent['scales'].cuda();cache={};details=[];gr=np.load(out/'gradients.npz')
   def errors(cc):
    key=hashlib.sha256(cc.numpy().tobytes()).hexdigest()
    if key not in cache:
     vals=[];predictions=[]
     for evaluator in [ev,alt]:
      _,pr=evaluator.full(cc.cuda(),s,x,y);vals.append(int((pr!=labels).sum()));predictions.append(pr)
     np.savez_compressed(out/'train_evaluations'/f'{key}.npz',codes=cc.numpy(),predictions=np.stack(predictions))
     cache[key]=vals
    return cache[key]
   steps=[json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()]
   for r in steps:
    step=r['step'];l=r['layer'];base_errors=errors(c);cc=c.clone();cc[r['indices']]=torch.tensor(r['values'],dtype=torch.int8);candidate_errors=errors(cc);gain=[a-b for a,b in zip(base_errors,candidate_errors)]
    if mode in ['full_guard','full_accuracy'] and r['guard']:
     assert r['guard'][0]['errors']==[base_errors[0],candidate_errors[0]]
    record=dict(step=step,selected=r['selected'],accepted=r['accepted'],nonstay=bool(r['indices']),base_errors=base_errors,candidate_errors=candidate_errors,gain=gain)
    if step<=16:
     targets=numpy_targets(c[OFF[l]:OFF[l+1]].numpy(),gr[f'q{step}'],mode,step);all_errors=[]
     for target in targets:
      tc=c.clone();tc[OFF[l]:OFF[l+1]]=torch.from_numpy(target);all_errors.append(errors(tc))
     best=[min(a[k] for a in all_errors) for k in [0,1]];record.update(all_candidate_errors=all_errors,best_gain=[base_errors[k]-best[k] for k in [0,1]],selection_regret=[candidate_errors[k]-best[k] for k in [0,1]],missed_available_improvement=[base_errors[k]>best[k] and (not r['accepted'] or gain[k]<=0) for k in [0,1]])
     if mode=='full_accuracy':assert [a[0] for a in all_errors]==r['selection'][0]['errors']
    details.append(record)
    if r['accepted']:c=cc
   final=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert torch.equal(c,final['codes']);dump(out/'decision_diagnostic.json',details)
   groups={}
   for name,take in [('accepted',True),('rejected_nonstay',False)]:
    rr=[r for r in details if r['nonstay'] and r['accepted']==take];groups[name]=dict(n=len(rr),primary_improve=sum(r['gain'][0]>0 for r in rr),primary_worse=sum(r['gain'][0]<0 for r in rr),robust_improve=sum(min(r['gain'])>0 for r in rr),robust_worse=sum(max(r['gain'])<0 for r in rr),shape_disagreement=sum(int(np.sign(r['gain'][0])!=np.sign(r['gain'][1])) for r in rr))
   fixed=[r for r in details if 'best_gain' in r];rows.append(dict(seed=seed,mode=mode,**groups,first16_opportunities=sum(r['best_gain'][0]>0 for r in fixed),first16_missed=sum(r['missed_available_improvement'][0] for r in fixed),first16_selection_regret=sum(r['selection_regret'][0]>0 for r in fixed),train_gain=[a-b for a,b in zip(errors(parent['codes']),errors(c))]))
   dump(R/'RUNNING.json',dict(status='decision_audit',seed=seed,mode=mode,runs_done=len(rows)));print('E141 DECISION AUDIT',seed,mode,groups,flush=True);gr.close()
 return dict(runs=rows,seconds=time.perf_counter()-started,all_selected_nonstay_both_shapes=True,first16_all_seven_candidates_both_shapes=True)
def write_report(rows,comparisons,diagnostic):
 lines=['# E141：全train精度による採否の対照実験','','同じ親3seedから各60秒。batch_accuracy：S8192精度選択＋G8192精度採否。full_guard：S8192精度選択＋全train50000精度採否。full_accuracy：全trainで7候補を精度選択し、stayより厳密改善のみ採択（評価再利用）。精度同点はstay優先、次に候補順。CE条件なし。提案は共通CE感度RMS、統計carry、k=0/1/2/4/8/16/32。抽出乱数と開始点を揃えるが採否分岐後の候補は同一ではない。','','|seed|方式|終端検証精度%|CE|step16精度%|step32精度%|更新試行|採択|秒|','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  f=lambda k:f"{100*r[k]['accuracy']:.2f}" if r[k] else '未到達'
  lines.append(f"|{r['seed']}|{r['mode']}|{f('final_validation')}|{r['final_validation']['loss']:.8f}|{f('step16_validation')}|{f('step32_validation')}|{r['steps']}|{r['accepted']}|{r['loop_seconds']:.2f}|")
 lines+=['','|方式|対batch検証精度差pp seed0/1/2|平均pp|別形状平均pp|確認候補|','|---|---|---:|---:|---|']
 for r in comparisons:lines.append(f"|{r['mode']}|{[round(d['accuracy_pp'],4) for d in r['differences']]}|{r['mean_accuracy_pp']:+.4f}|{r['mean_alternate_pp']:+.4f}|{r['confirmation_candidate']}|")
 lines+=['','|seed|方式|採択数|採択の全train悪化（256）|採択の両形状悪化|棄却非stay数|棄却の全train改善（256）|最初16試行の改善機会/取り逃し|train正解増（256/8192）|','|---:|---|---:|---:|---:|---:|---:|---|---|']
 for r in diagnostic['runs']:
  a=r['accepted'];b=r['rejected_nonstay'];lines.append(f"|{r['seed']}|{r['mode']}|{a['n']}|{a['primary_worse']}|{a['robust_worse']}|{b['n']}|{b['primary_improve']}|{r['first16_opportunities']}/{r['first16_missed']}|{r['train_gain']}|")
 lines+=['','主評価は固定時間終端の検証精度。確認候補は対batch平均+.04pp以上・全seed非悪化・親平均非悪化を主/別形状双方で満たすこと。step16/32は固定試行回数の副比較であり、採択回数固定ではない。CE-bestはsummaryに別保存し主判定に使わない。','','全train判定は同じ訓練集合上の経験精度を保証するもので、未知データの精度保証ではない。full_accuracyは独立guardではなく同じ50000例の評価再利用。主形状256では実測値との一致を監査、8192は丸め境界差の診断。全軌跡の選択候補を両形状の全trainで再評価。最初16試行は全7候補も両形状で測定し、同一状態における機会と選択時の取り逃しを測る。検証データは採否に使わず公式test未使用。','','前処理/初回グラフ監査は時計外。通常提案/採否/記録/検証は時計内。終了後診断は時計外、費用別記録。全checkpoint/EMA/CPU候補列挙/採否/初回例別集計/終端再評価/入力ソースhash監査。利用済み3親・短時間試験なので最終採用ではない。']
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E141_全train精度採否の対照実験.md').write_text(body)
def archive():
 report=HERE.parent/'doc/TDT-v6.0_E141_全train精度採否の対照実験.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E141_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E141 COMPLETE, archive verified',flush=True)
@torch.no_grad()
def main():
 freeze();setup(0);t=time.perf_counter();data=datasets();ev=Evaluator(256);alt=Evaluator(8192);dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_evaluator_seconds=time.perf_counter()-t))
 for seed in [0,1,2]:
  dump(R/'RUNNING.json',dict(status='preflight',seed=seed,pid=os.getpid()));t=time.perf_counter();pool=torch.cuda.graph_pool_handle();es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in range(16)];cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);a=preflight(es,cp,data);a['preparation_and_audit_seconds']=time.perf_counter()-t;dump(R/f'SEED_PREFLIGHT-s{seed}.json',a)
  order=MODES[seed:]+MODES[:seed]
  for mode in order:train(seed,mode,cp,es,ev,data)
  del es;gc.collect();torch.cuda.empty_cache()
 dump(R/'RUNNING.json',dict(status='final_audit',pid=os.getpid()));audit_and_finish(ev,alt,data)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
