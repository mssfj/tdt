"""E135 separate candidate and accuracy-decision interventions, fixed short clocks."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump,checkpoint
from moment_vector_engine import MomentVectorEngine
from diagnose_v60_e127 import Evaluator,stats
from diagnose_v60_e134 import ranked
from forward_coordinate_engine_v2 import KS
R=HERE/'results/e135-v60-20260925'
MODES=['control','singles','diversity','accuracy','accuracy_consensus']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def select_index(mode,blocks):
 if mode=='accuracy_consensus':
  a,b=[np.asarray(v['errors']) for v in blocks];valid=(a<=a[0])&(b<=b[0])&(a+b<a[0]+b[0]);ix=np.flatnonzero(valid);return int(min(ix,key=lambda j:(int(a[j]+b[j]),int(j)))) if len(ix) else 0
 if mode=='accuracy':return int(np.argmin(blocks[0]['errors']))
 return int(np.argmin(blocks[0]['ce']))
def guard_accept(mode,blocks):
 if not blocks:return False
 if mode=='accuracy_consensus':
  ds=[b['errors'][1]-b['errors'][0] for b in blocks];return all(d<=0 for d in ds) and sum(ds)<0
 if mode=='accuracy':return blocks[0]['errors'][1]<blocks[0]['errors'][0]
 return blocks[0]['ce'][1]<blocks[0]['ce'][0]
def reference_select(mode,blocks):
 n=len(blocks[0]['errors'])
 if mode=='accuracy_consensus':
  candidates=[j for j in range(1,n) if all(b['errors'][j]<=b['errors'][0] for b in blocks) and sum(b['errors'][j] for b in blocks)<sum(b['errors'][0] for b in blocks)]
  return sorted(candidates,key=lambda j:(sum(b['errors'][j] for b in blocks),j))[0] if candidates else 0
 key='errors' if mode=='accuracy' else 'ce';return sorted(range(n),key=lambda j:(blocks[0][key][j],j))[0]
def cpu_audit():
 rng=np.random.default_rng(1350000)
 for _ in range(1000):
  blocks=[dict(errors=rng.integers(0,6,13).tolist(),ce=rng.integers(0,6,13).astype(float).tolist()) for _ in range(2)]
  for mode in MODES:
   bs=blocks if mode=='accuracy_consensus' else blocks[:1];assert select_index(mode,bs)==reference_select(mode,bs)
   gs=[dict(errors=b['errors'][:2],ce=b['ce'][:2]) for b in bs]
   if mode=='accuracy_consensus':ref=all(b['errors'][1]<=b['errors'][0] for b in gs) and sum(b['errors'][1] for b in gs)<sum(b['errors'][0] for b in gs)
   else:key='errors' if mode=='accuracy' else 'ce';ref=gs[0][key][1]<gs[0][key][0]
   assert guard_accept(mode,gs)==ref
 return dict(passed=True,cases=5000)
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
 shutil.copy2(HERE/'E135_SEPARATE_CANDIDATES_ACCURACY_PROTOCOL.md',src)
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
 c,s=cp['codes'].cuda(),cp['scales'].cuda();x,y=data[0];rng=np.random.default_rng(1351000);expected=[];restore(es,cp)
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
 out=R/'runs'/f's{seed}'/mode;out.mkdir(parents=True);prep=time.perf_counter();restore(es,cp);c,s=cp['codes'].cuda(),cp['scales'].cuda();fixed=s.clone();x,y=data[0];dr=np.random.default_rng(1355000+seed);vr=np.random.default_rng(1356000+seed)
 cfg=dict(seed=seed,mode=mode,seconds=30,proposal_batch=8192,scoring_chunk=256,data_seed=1355000+seed,statistics='carry',primary='terminal_accuracy',test_evaluations=0);dump(out/'config.json',cfg)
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
   step+=1;l=(step-1)%16;pi,si,gi,s2,g2=dr.choice(len(x),5*8192,replace=False).reshape(5,8192);e=es[l];base=c[OFF[l]:OFF[l+1]];actual=e.propose(c,s,x[pi],y[pi],vr).clone();score=e.first/(1-.9**e.t)/((e.second/(1-.99**e.t)).sqrt()+1e-8);targets=[base.clone()]+ranked(base,score);assert torch.equal(torch.stack(targets),actual)
   if mode=='singles':targets+=ranked(base,score,offset=1,singles=True)
   if mode=='diversity':targets+=ranked(base,score,offset=32)
   gradients[f'g{step}']=e.gradient.cpu().numpy().copy();gradients[f'q{step}']=score.cpu().numpy().copy()
   def score_batch(zs,ids,name):
    nonlocal score_examples
    ce=[];errors=[]
    for j,z in enumerate(zs):
     cc=c.clone();cc[OFF[l]:OFF[l+1]]=z;ls,pr=ev.full(cc,s,x[ids],y[ids]);ce.append(float(ls.astype(float).mean()));errors.append(int((pr!=y[ids].cpu().numpy()).sum()));score_examples+=len(ids)
     if step==1:first_arrays[f'{name}_loss_{j}']=ls;first_arrays[f'{name}_pred_{j}']=pr
    if step==1:first_arrays[f'{name}_ids']=ids.copy()
    return dict(ce=ce,errors=errors)
   sb=[score_batch(targets,si,'S1')]
   if mode=='accuracy_consensus':sb.append(score_batch(targets,s2,'S2'))
   j=select_index(mode,sb);assert j==reference_select(mode,sb);local=targets[j];ci=torch.nonzero(local!=base).flatten();gb=[]
   if len(ci):
    gb=[score_batch([base,local],gi,'G1')]
    if mode=='accuracy_consensus':gb.append(score_batch([base,local],g2,'G2'))
   take=bool(len(ci) and guard_accept(mode,gb));idx=ci+int(OFF[l]);values=local[ci].clone();assert len(ci)<=32 and bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all())
   if take:c[idx]=values;accepted+=1;changes+=len(ci)
   rec=dict(step=step,layer=l,selected=j,selection=sb,guard=gb,indices=idx.cpu().tolist(),values=values.cpu().tolist(),accepted=take,scoring_examples=8192*(len(targets)*len(sb)+2*len(gb)));log.write(json.dumps(rec)+'\n');log.flush();assert torch.equal(s,fixed);torch.cuda.synchronize();elapsed=time.perf_counter()-start
   if elapsed-last_eval>=10 or step==16 or elapsed>=30:
    v=val()
    if v['loss']<best-1e-7:best=v['loss'];beststep=step;save('best_ce.pt',elapsed)
    record(elapsed);save('latest.pt',elapsed);last_eval=elapsed
    if step==16:save('step16.pt',elapsed)
   if elapsed>=30:break
  save('last.pt',time.perf_counter()-start)
 loop=time.perf_counter()-start;np.savez_compressed(out/'gradients.npz',**gradients);np.savez_compressed(out/'first_step.npz',**first_arrays)
 result=dict(status='complete',seed=seed,mode=mode,steps=step,accepted=accepted,changes=changes,scoring_examples=score_examples,loop_seconds=loop,preparation_seconds=prep,parent_validation=cp['validation'],final_validation=v,best_step=beststep,best_validation=torch.load(out/'best_ce.pt',map_location='cpu',weights_only=False)['validation'],step16_validation=torch.load(out/'step16.pt',map_location='cpu',weights_only=False)['validation'] if (out/'step16.pt').exists() else None)
 dump(out/'summary.json',result);print('E135 RUN',seed,mode,'steps',step,'accepted',accepted,'accuracy',v['accuracy'],flush=True)

def numpy_targets(base,q,mode):
 costs=[min(-float(a) if b>-1 else float('inf'),float(a) if b<1 else float('inf')) for b,a in zip(base,q)];order=sorted(range(len(base)),key=lambda j:(costs[j],j));dirs=np.array([-1 if (-float(a) if b>-1 else float('inf'))<=(float(a) if b<1 else float('inf')) else 1 for b,a in zip(base,q)],dtype=np.int8)
 def z(ix):
  v=base.copy()
  for j in ix:
   if costs[j]<0:v[j]+=dirs[j]
  return v
 targets=[base.copy()]+[z(order[:k]) for k in KS[1:]]
 if mode=='singles':targets += [z([j]) for j in order[1:7]]
 if mode=='diversity':targets += [z(order[32:32+k]) for k in KS[1:]]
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
    l=(step-1)%16;assert step==r['step'] and l==r['layer'];base=c[OFF[l]:OFF[l+1]].numpy();targets=numpy_targets(base,gr[f'q{step}'],mode);j=reference_select(mode,r['selection']);assert j==r['selected'];expected=targets[j];idx=np.flatnonzero(expected!=base)+OFF[l];assert idx.tolist()==r['indices'] and expected[idx-OFF[l]].tolist()==r['values'];assert np.all(np.abs(expected)<=1) and np.all(np.abs(expected.astype(int)-base.astype(int))<=1)
    gs=r['guard']
    if mode=='accuracy_consensus':take=bool(len(idx) and all(b['errors'][1]<=b['errors'][0] for b in gs) and sum(b['errors'][1] for b in gs)<sum(b['errors'][0] for b in gs))
    else:k='errors' if mode=='accuracy' else 'ce';take=bool(len(idx) and gs and gs[0][k][1]<gs[0][k][0])
    assert take==r['accepted']
    if take:c[idx]=torch.as_tensor(r['values'],dtype=torch.int8);accepted+=1;changes+=len(idx)
    a=es[l];g=torch.from_numpy(gr[f'g{step}']);a['first'].mul_(.9).add_(g,alpha=.1);a['second'].mul_(.99).addcmul_(g,g,value=.01);a['t']+=1;check(step);scoring+=r['scoring_examples']
   gr.close();assert (len(steps),accepted,changes,scoring)==tuple(summary[k] for k in ['steps','accepted','changes','scoring_examples'])
   metrics=read(out/'metrics.json');best=metrics[0]
   for m in metrics[1:]:
    if m['loss']<best['loss']-1e-7:best=m
   assert best['step']==summary['best_step']==cps['best_ce']['step'];assert best['loss']==summary['best_validation']['loss'];assert metrics[-1]['seconds']>=30 and metrics[-1]['step']==len(steps)
   with np.load(out/'first_step.npz') as f:
    r=steps[0]
    for prefix,blocks in [('S',r['selection']),('G',r['guard'])]:
     for bi,block in enumerate(blocks,1):
      name=f'{prefix}{bi}';labels=data[0][1][f[name+'_ids']].cpu().numpy()
      for j in range(len(block['ce'])):assert float(f[f'{name}_loss_{j}'].astype(float).mean())==block['ce'][j] and int((f[f'{name}_pred_{j}']!=labels).sum())==block['errors'][j]
   ls,pr=ev.full(c.cuda(),s.cuda(),*data[1]);v=stats(ls,pr,data[1][1].cpu().numpy());assert v==summary['final_validation'];la,pa=alt.full(c.cuda(),s.cuda(),*data[1]);summary['alternate_validation']=stats(la,pa,data[1][1].cpu().numpy());summary['alternate_parent_accuracy']=parent_alt;rows.append(summary)
 comparisons=[]
 for mode,control in [(m,'control') for m in MODES[1:]]+[('accuracy_consensus','accuracy')]:
  ds=[]
  for seed in [0,1,2]:
   a=next(r for r in rows if r['seed']==seed and r['mode']==mode);b=next(r for r in rows if r['seed']==seed and r['mode']==control)
   ds.append(dict(seed=seed,accuracy_pp=100*(a['final_validation']['accuracy']-b['final_validation']['accuracy']),parent_pp=100*(a['final_validation']['accuracy']-a['parent_validation']['accuracy']),ce_delta=a['final_validation']['loss']-b['final_validation']['loss'],alternate_pp=100*(a['alternate_validation']['accuracy']-b['alternate_validation']['accuracy']),alternate_parent_pp=100*(a['alternate_validation']['accuracy']-a['alternate_parent_accuracy']),step16_pp=100*(a['step16_validation']['accuracy']-b['step16_validation']['accuracy']) if a['step16_validation'] and b['step16_validation'] else None))
  passed=lambda k,p:np.mean([d[k] for d in ds])>=.04-1e-9 and all(d[k]>=-1e-9 for d in ds) and np.mean([d[p] for d in ds])>=-1e-9
  primary=bool(passed('accuracy_pp','parent_pp'));alternate=bool(passed('alternate_pp','alternate_parent_pp'));comparisons.append(dict(mode=mode,control=control,differences=ds,mean_accuracy_pp=float(np.mean([d['accuracy_pp'] for d in ds])),mean_alternate_pp=float(np.mean([d['alternate_pp'] for d in ds])),primary_passed=primary,alternate_passed=alternate,confirmation_candidate=primary and alternate))
 dump(R/'summary.json',dict(status='complete',runs=rows,comparisons=comparisons,test_evaluations=0,adopted=False));dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,runs=15,all_checkpoint_replay=True,ema_and_t_verified=True,candidate_cpu_enumeration=True,selection_guard_verified=True,first_step_example_reduction=True,terminal_validation_remeasured=True,source_input_hashes_verified=True,audit_and_terminal_shape_seconds=time.perf_counter()-started));write_report(rows,comparisons)
 dump(R/'FINAL_STATUS.json',dict(status='complete',runs=15,confirmation_candidates=[r['mode'] for r in comparisons if r['control']=='control' and r['confirmation_candidate']],test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete',runs=15));archive()

def write_report(rows,comparisons):
 lines=['# E135：候補分解・多様化と精度採否安定化の分離比較','','終端3seedの共通親から5条件各30秒。主指標は固定終端精度。CE改善は判定条件にしない。統計継承、採否の評価形状は全条件chunk256。testなし。','','|方式|比較対照|seed0差pp|seed1差pp|seed2差pp|平均差pp|別形状平均差pp|主基準|別形状基準|','|---|---|---:|---:|---:|---:|---:|---|---|']
 for r in comparisons:
  ds=r['differences'];lines.append(f"|{r['mode']}|{r['control']}|{ds[0]['accuracy_pp']:+.3f}|{ds[1]['accuracy_pp']:+.3f}|{ds[2]['accuracy_pp']:+.3f}|{r['mean_accuracy_pp']:+.3f}|{r['mean_alternate_pp']:+.3f}|{r['primary_passed']}|{r['alternate_passed']}|")
 lines+=['','基準：対応終端精度平均+.04pp以上、全seed非悪化、親に対する平均差非負。主/別形状とも通過なら次の確認候補。短期探索であり最終採択ではない。','','|seed|方式|終端精度%|終端CE|CE-best精度%|step16精度%|step数|採択数|変更数|loop秒|準備秒|','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  fixed=f"{100*r['step16_validation']['accuracy']:.2f}" if r['step16_validation'] else '未到達';lines.append(f"|{r['seed']}|{r['mode']}|{100*r['final_validation']['accuracy']:.2f}|{r['final_validation']['loss']:.9f}|{100*r['best_validation']['accuracy']:.2f}|{fixed}|{r['steps']}|{r['accepted']}|{r['changes']}|{r['loop_seconds']:.2f}|{r['preparation_seconds']:.2f}|")
 lines+=['','singles/diversityは各13候補でCE採否共通、accuracy/accuracy_consensusは通常7候補共通。後者同士の差が採否安定化の比較。組合せ方式は実行していない。候補生成・S/G・監査計算・validation/保存は時計内、追加費用を含む。共通graph準備/事前監査・データ準備・最後の別形状診断費用はenvironment/SEED_PREFLIGHT/INTEGRITY_AUDITに別記。','','対照も採否chunk256・FP64損失集計へ統一しているため、旧8192一括CE対照のスループット再現ではない。親学習時間は各3600秒で別費用。共通親は探索利用済みのseed0/1/2、短期結果から原初期化長期・未知testの改善は主張しない。','','全checkpoint再構成・勾配からのEMA/t・CPU候補列挙・採否・初回例別評価・終端再評価・ソース/親hashを監査。重みは常に合法三値隣接変更、scale固定。一次結果tdt_mnist/results/e135-v60-20260925/。']
 text='\n'.join(lines)+'\n';(R/'README.md').write_text(text);(HERE.parent/'doc/TDT-v6.0_E135_候補生成と精度採否の分離比較.md').write_text(text)
def archive():
 report=HERE.parent/'doc/TDT-v6.0_E135_候補生成と精度採否の分離比較.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E135_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E135 COMPLETE, archive verified',flush=True)
@torch.no_grad()
def main():
 freeze();setup(0);t=time.perf_counter();data=datasets();ev=Evaluator(256);alt=Evaluator(8192);dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_evaluator_seconds=time.perf_counter()-t))
 for seed in [0,1,2]:
  dump(R/'RUNNING.json',dict(status='preflight',seed=seed,pid=os.getpid()));t=time.perf_counter();pool=torch.cuda.graph_pool_handle();es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in range(16)];cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);a=preflight(es,cp,data);a['preparation_and_audit_seconds']=time.perf_counter()-t;dump(R/f'SEED_PREFLIGHT-s{seed}.json',a)
  order=MODES if seed==0 else list(reversed(MODES)) if seed==1 else ['accuracy','accuracy_consensus','control','singles','diversity']
  for mode in order:train(seed,mode,cp,es,ev,data)
  del es;gc.collect();torch.cuda.empty_cache()
 dump(R/'RUNNING.json',dict(status='final_audit',pid=os.getpid()));audit_and_finish(ev,alt,data)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
