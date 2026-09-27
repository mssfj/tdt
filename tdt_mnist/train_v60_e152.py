"""Short continuous comparison of conditional RMS/raw/direct accuracy ranking."""
import ast, hashlib, json, os, shutil, time, traceback, zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE, OFF, setup, datasets, dump, checkpoint
from moment_vector_engine import MomentVectorEngine
from diagnose_v60_e127 import Evaluator, stats
from diagnose_v60_e150 import order_edges, reference_edges, cpu_moment, measure
from diagnose_v60_e151 import pool_edges, cpu_preflight
R=HERE/'results/e152-v60-20260926'
MODES=['rms','raw','accuracy']; STAGES=['early','middle','late']; BUDGET=30

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def load(p): return torch.load(p,map_location='cpu',weights_only=False)
def freeze():
 R.mkdir(exist_ok=False); (R/'sources').mkdir(); (R/'inputs').mkdir(); todo=[Path(__file__).stem]; seen=set()
 while todo:
  name=todo.pop()
  if name in seen: continue
  seen.add(name); p=HERE/(name+'.py'); shutil.copy2(p,R/'sources'/p.name)
  for node in ast.walk(ast.parse(p.read_text())):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for n in names:
    if n and (HERE/(n.split('.')[0]+'.py')).exists(): todo.append(n.split('.')[0])
 shutil.copy2(HERE/'E152_CONTINUOUS_RANK_PROTOCOL.md',R/'sources'); refs={}; old=HERE/'results/e150-v60-20260926'; manifest=read(old/'archive_manifest.json')
 assert read(old/'INTEGRITY_AUDIT.json')['passed']
 for seed in range(3):
  for stage in STAGES:
   p=old/'inputs'/f's{seed}-{stage}.pt'; assert sha(p)==manifest[str(p.relative_to(HERE.parent))]; shutil.copy2(p,R/'inputs'/p.name); refs[p.name]=dict(path=str(p),sha256=sha(p))
 dump(R/'input_hashes.json',refs); dump(R/'source_hashes.json',{p.name:sha(p) for p in (R/'sources').iterdir()}); dump(R/'CPU_AUDIT.json',cpu_preflight())
def put(e,v):
 e.first.copy_(torch.as_tensor(v['first'])); e.second.copy_(torch.as_tensor(v['second'])); e.t=int(v['t'])
def state(e): return dict(first=e.first.cpu().numpy().copy(),second=e.second.cpu().numpy().copy(),t=e.t)
def sample(e,c,s,x,y,v):
 put(e,v); e.propose(c,s,x,y,None); q=e.first/(1-.9**e.t)/((e.second/(1-.99**e.t)).sqrt()+1e-8)
 return e.gradient.cpu().numpy().copy(),q.cpu().numpy().copy(),state(e)
def validation(ev,c,s,data): return stats(*ev.full(c,s,*data[1]),data[1][1].cpu().numpy())

@torch.no_grad()
def train(seed,stage,mode,cp,es,ev,data):
 out=R/'runs'/f's{seed}-{stage}'/mode; out.mkdir(parents=True); (out/'attempts').mkdir(); prep=time.perf_counter()
 c,s=cp['codes'].cuda(),cp['scales'].cuda(); x,y=data[0]; labels=y.cpu().numpy(); rng=np.random.default_rng(1525000+100*seed+STAGES.index(stage))
 for e,v in zip(es,cp['evidence']): put(e,v)
 v=validation(ev,c,s,data); assert v['accuracy']==cp['validation']['accuracy'] and abs(v['loss']-cp['validation']['loss'])<1e-6
 cfg=dict(seed=seed,stage=stage,mode=mode,budget_seconds=BUDGET,proposal_batch=8192,radius=.01,guard='fulltrain_strict_accuracy',test_evaluations=0)
 dump(out/'config.json',cfg); step=accepted=examples=0; extra_seconds=0.; best=v['loss']; metrics=[]
 def save(name,sec): checkpoint(out/name,c,s,cfg,step,validation=v,seconds=sec,evidence=[e.state_dict() for e in es],data_rng=rng.bit_generator.state)
 save('initial.pt',0); save('best_ce.pt',0); prep=time.perf_counter()-prep; start=time.perf_counter(); last_eval=0
 while True:
  step+=1; l=(step-1)%16; rank=((step-1)//16)%6; lo,hi=OFF[l:l+2]; e=es[l]; base=c[lo:hi].cpu().numpy().copy(); pi,ri=rng.choice(len(x),16384,replace=False).reshape(2,8192)
  gp,qp,common=sample(e,c,s,x[pi],y[pi],state(e)); a=order_edges(base,qp)[rank]; ca=c.clone(); ca[int(lo)+a[0]]+=a[1]
  go,qo,_=sample(e,c,s,x[ri],y[ri],common); gc,qc,_=sample(e,ca,s,x[ri],y[ri],common); put(e,common)
  pool=pool_edges(base,qo,qc,a); arrays=dict(P=pi,R=ri,gp=gp,qp=qp,go=go,qo=qo,gc=gc,qc=qc); targets=[]
  for i,d in pool:
   cc=ca.clone(); cc[int(lo)+i]+=d; targets.append(cc)
  rerank_start=time.perf_counter()
  if mode=='accuracy':
   costs=[]
   for j,cc in enumerate(targets):
    _,pr=ev.full(cc,s,x[ri],y[ri]); arrays[f'rpred{j}']=pr; costs.append(int((pr!=labels[ri]).sum())); examples+=len(ri)
   extra_seconds+=time.perf_counter()-rerank_start
  else: costs=[float((qc if mode=='rms' else gc)[i])*d for i,d in pool]
  j=min(range(4),key=lambda k:costs[k]); cc=targets[j]; _,before=ev.full(c,s,x,y); _,after=ev.full(cc,s,x,y); examples+=2*len(x); errors=[int((pr!=labels).sum()) for pr in [before,after]]; take=errors[1]<errors[0]
  arrays.update(before=before,after=after); np.savez_compressed(out/'attempts'/f'{step:05d}.npz',**arrays)
  rec=dict(step=step,layer=l,rank=rank,A=a,pool=pool,costs=costs,selected=j,errors=errors,accepted=take)
  with (out/'steps.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
  if take: c=cc; accepted+=1
  torch.cuda.synchronize(); elapsed=time.perf_counter()-start
  if step%16==0 or elapsed-last_eval>=10 or elapsed>=BUDGET:
   v=validation(ev,c,s,data)
   if v['loss']<best-1e-7: best=v['loss']; save('best_ce.pt',time.perf_counter()-start)
   if step in [16,32]: save(f'step{step}.pt',time.perf_counter()-start)
   save('latest.pt',time.perf_counter()-start); last_eval=time.perf_counter()-start
   metrics.append(dict(step=step,seconds=last_eval,validation=v)); dump(out/'metrics.json',metrics)
  elapsed=time.perf_counter()-start
  dump(R/'RUNNING.json',dict(status='training',pid=os.getpid(),seed=seed,stage=stage,mode=mode,step=step,accepted=accepted,seconds=elapsed))
  if elapsed>=BUDGET:
   # Overhead may cross the boundary after an attempt with no scheduled validation.
   if not metrics or metrics[-1]['step']!=step:
    v=validation(ev,c,s,data)
    if v['loss']<best-1e-7: best=v['loss']; save('best_ce.pt',time.perf_counter()-start)
   break
 save('last.pt',time.perf_counter()-start)
 row=dict(**cfg,steps=step,accepted=accepted,scoring_examples=examples,extra_r_seconds=extra_seconds,loop_seconds=time.perf_counter()-start,preparation_seconds=prep,parent_validation=cp['validation'],final_validation=v,best_validation=load(out/'best_ce.pt')['validation'])
 dump(out/'summary.json',row); print('E152 RUN',seed,stage,mode,'steps',step,'accepted',accepted,'accuracy',v['accuracy'],flush=True)

@torch.no_grad()
def audit(ev,alt,data):
 rows=[]; labels=data[0][1].cpu().numpy(); started=time.perf_counter()
 for seed in range(3):
  for stage in STAGES:
   cp=load(R/'inputs'/f's{seed}-{stage}.pt')
   for mode in MODES:
    out=R/'runs'/f's{seed}-{stage}'/mode; row=read(out/'summary.json'); c=cp['codes'].clone(); s=cp['scales']; evidence=[dict(first=v['first'].numpy().copy(),second=v['second'].numpy().copy(),t=v['t']) for v in cp['evidence']]; cps=[load(p) for p in out.glob('*.pt')]; rng=np.random.default_rng(1525000+100*seed+STAGES.index(stage)); records=[json.loads(t) for t in (out/'steps.jsonl').read_text().splitlines()]
    def check(step):
     for saved in cps:
      if saved['step']!=step: continue
      assert torch.equal(c,saved['codes']) and torch.equal(s,saved['scales'])
      assert saved['data_rng']==rng.bit_generator.state
      for a,b in zip(evidence,saved['evidence']):
       assert a['t']==b['t'] and np.allclose(a['first'],b['first'].numpy(),atol=1e-9,rtol=1e-5) and np.allclose(a['second'],b['second'].numpy(),atol=1e-10,rtol=1e-5)
    check(0)
    for step,r in enumerate(records,1):
     l=(step-1)%16; lo,hi=OFF[l:l+2]; assert r['step']==step and r['layer']==l and r['rank']==((step-1)//16)%6
     with np.load(out/'attempts'/f'{step:05d}.npz') as z:
      ids=rng.choice(50000,16384,replace=False).reshape(2,8192); assert np.array_equal(z['P'],ids[0]) and np.array_equal(z['R'],ids[1]); base=c[lo:hi].numpy(); evidence[l],qp=cpu_moment(evidence[l],z['gp']); assert np.allclose(qp,z['qp'],atol=1e-5,rtol=1e-4)
      for g,q in [('go','qo'),('gc','qc')]:
       _,qq=cpu_moment(evidence[l],z[g]); assert np.allclose(qq,z[q],atol=1e-5,rtol=1e-4)
      a=reference_edges(base,z['qp'])[r['rank']]; assert list(a)==r['A']; pool=pool_edges(base,z['qo'],z['qc'],a,True); assert [list(v) for v in pool]==r['pool']; targets=[]
      for i,d in pool:
       cc=c.clone(); cc[int(lo)+a[0]]+=a[1]; cc[int(lo)+i]+=d; assert int((cc!=c).sum())==2 and bool((cc.abs()<=1).all()); targets.append(cc)
      if mode=='accuracy':
       costs=[]
       for j,cc in enumerate(targets):
        _,pr=ev.full(cc.cuda(),s.cuda(),data[0][0][ids[1]],data[0][1][ids[1]]); assert np.array_equal(pr,z[f'rpred{j}']); costs.append(int((pr!=labels[ids[1]]).sum()))
      else: costs=[float(z['qc' if mode=='rms' else 'gc'][i])*d for i,d in pool]
      assert costs==r['costs']; j=min(range(4),key=lambda k:costs[k]); assert j==r['selected']; errors=[]
      for cc,name in [(c,'before'),(targets[j],'after')]:
       _,pr=ev.full(cc.cuda(),s.cuda(),*data[0]); assert np.array_equal(pr,z[name]); errors.append(int((pr!=labels).sum()))
      assert errors==r['errors'] and (errors[1]<errors[0])==r['accepted']
      if r['accepted']: c=targets[j]
     check(step)
    assert len(records)==row['steps'] and sum(r['accepted'] for r in records)==row['accepted']; assert row['loop_seconds']>=BUDGET
    assert validation(ev,c.cuda(),s.cuda(),data)==row['final_validation']; row['alternate_validation']=validation(alt,c.cuda(),s.cuda(),data); row['alternate_parent_validation']=validation(alt,cp['codes'].cuda(),s.cuda(),data); row['fixed_steps']={}
    for step in [16,32]:
     p=out/f'step{step}.pt'
     if p.exists():
      saved=load(p); vv=validation(ev,saved['codes'].cuda(),s.cuda(),data); assert vv==saved['validation']; row['fixed_steps'][str(step)]=dict(primary=vv,alternate=validation(alt,saved['codes'].cuda(),s.cuda(),data))
    rows.append(row); dump(R/'RUNNING.json',dict(status='audit',completed_runs=len(rows),planned_runs=27)); print('E152 AUDIT',len(rows),flush=True)
 for n,h in read(R/'source_hashes.json').items(): assert sha(R/'sources'/n)==h
 for n,v in read(R/'input_hashes.json').items(): assert sha(R/'inputs'/n)==v['sha256'] and sha(Path(v['path']))==v['sha256']
 dump(R/'summary.json',dict(runs=rows,test_evaluations=0,adopted=False)); dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,runs=27,checkpoint_code_ema_rng_replay=True,all_guard_predictions_remeasured=True,all_direct_R_predictions_remeasured=True,source_input_hashes_verified=True,seconds=time.perf_counter()-started))
 report(rows); dump(R/'FINAL_STATUS.json',dict(status='complete',runs=27,adopted=False,test_evaluations=0)); dump(R/'RUNNING.json',dict(status='complete',runs=27)); archive()

def report(rows):
 lines=['# E152：条件付き候補の3方式・短期連続学習','','各30秒×3方式×3 seed×3学習段階。追加R forwardを含む。精度を主指標とし、CE-bestは補助。1試行1つのAと共通規則のB候補4個。軌跡分岐後の候補そのものは同一ではない。','','|段階|seed|方式|終端精度%|別形状%|親比pp|CE|試行/採択|時計秒|追加R秒|','|---|---:|---|---:|---:|---:|---:|---|---:|---:|']
 for r in rows:
  lines.append(f"|{r['stage']}|{r['seed']}|{r['mode']}|{100*r['final_validation']['accuracy']:.2f}|{100*r['alternate_validation']['accuracy']:.2f}|{100*(r['final_validation']['accuracy']-r['parent_validation']['accuracy']):+.2f}|{r['final_validation']['loss']:.7f}|{r['steps']}/{r['accepted']}|{r['loop_seconds']:.2f}|{r['extra_r_seconds']:.2f}|")
 lines+=['','## RMSとの差（pp）','']
 comparisons=[]
 for stage in STAGES:
  for mode in MODES[1:]:
   a=[next(r for r in rows if r['stage']==stage and r['seed']==seed and r['mode']==mode) for seed in range(3)]; b=[next(r for r in rows if r['stage']==stage and r['seed']==seed and r['mode']=='rms') for seed in range(3)]; d=[100*(x['final_validation']['accuracy']-y['final_validation']['accuracy']) for x,y in zip(a,b)]; da=[100*(x['alternate_validation']['accuracy']-y['alternate_validation']['accuracy']) for x,y in zip(a,b)]; passed=all(np.mean(v)>=.04-1e-9 and min(v)>=-1e-9 for v in [d,da]) and all(np.mean([x[v]['accuracy']-x[p]['accuracy'] for x in a])>=-1e-9 for v,p in [('final_validation','parent_validation'),('alternate_validation','alternate_parent_validation')]); comparisons.append(dict(stage=stage,mode=mode,primary_pp=d,alternate_pp=da,confirmation_candidate=bool(passed))); lines.append(f'- {stage} / {mode}: seed差 {[round(v,4) for v in d]}、平均 {np.mean(d):+.4f}、別形状平均 {np.mean(da):+.4f}、事前確認基準 {passed}。')
 lines+=['','固定16/32試行・CE-best・評価例数はsummary.jsonに保存。未到達の固定試行数へ延長しない。短期・既使用親での探索であり最終採用を意味しない。段階を混ぜて優劣を判断しない。全train採否・R実測選択を再計算し、コード/EMA/RNG/候補/終端両形状を監査。test未使用。','']
 body='\n'.join(lines); (R/'README.md').write_text(body); p=HERE.parent/'doc/TDT-v6.0_E152_条件付き候補順位の連続学習.md'; p.write_text(body); dump(R/'comparisons.json',comparisons)
 status=HERE/'RESEARCH_STATUS_20260924.md'; status.write_text('## E152 完了（2026-09-26）\n\nRMS・生感度・実測精度の27短期連続走と監査を完了。結果: `doc/TDT-v6.0_E152_条件付き候補順位の連続学習.md`。段階別の精度比較、追加計算費用込み。\n\n'+status.read_text())
 index=HERE.parent/'doc/tdt-v6-paper/README.md'
 with index.open('a') as f: f.write('\n- [E152：条件付き候補順位の連続学習](../TDT-v6.0_E152_条件付き候補順位の連続学習.md)\n')
def archive():
 files=sorted(p for p in R.rglob('*') if p.is_file()); manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files}; dump(R/'archive_manifest.json',manifest); files.append(R/'archive_manifest.json'); dest=HERE.parent/'doc/TDT-v6.0_E152_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files: z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items(): assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n'); print('E152 COMPLETE archive verified',flush=True)
@torch.no_grad()
def main():
 freeze(); setup(0); prep=time.perf_counter(); data=datasets(); ev=Evaluator(256); alt=Evaluator(8192); pool=torch.cuda.graph_pool_handle(); es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in range(16)]; cp=load(R/'inputs/s0-early.pt')
 for l,e in enumerate(es):
  v=cp['evidence'][l]; st=dict(first=v['first'].numpy(),second=v['second'].numpy(),t=v['t']); measure(e,cp['codes'].cuda(),cp['scales'].cuda(),data[0][0][:8192],data[0][1][:8192],st)
 dump(R/'PREFLIGHT.json',dict(passed=True,all16_graph_eager_ema=True,seconds=time.perf_counter()-prep,gpu=torch.cuda.get_device_name(0)))
 for stage in STAGES:
  for seed in range(3):
   cp=load(R/'inputs'/f's{seed}-{stage}.pt'); shift=(seed+STAGES.index(stage))%3
   for mode in MODES[shift:]+MODES[:shift]: train(seed,stage,mode,cp,es,ev,data)
 audit(ev,alt,data)
if __name__=='__main__':
 try: main()
 except Exception:
  if R.exists(): dump(R/'FAILED.json',dict(traceback=traceback.format_exc()))
  traceback.print_exc(); raise
