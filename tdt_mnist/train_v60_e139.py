"""E139 softplus selection replication across additional data orders."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump,checkpoint
from moment_vector_engine import MomentVectorEngine
from diagnose_v60_e127 import Evaluator,stats
from margin_decision_evaluator import MarginEvaluator,audit_scores
from activation_evaluator import evaluate_activation
from diagnose_v60_e134 import ranked
from forward_coordinate_engine_v2 import KS
R=HERE/'results/e139-v60-20260925'
MODES=['control','softplus']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metric(mode):return 'ce' if mode=='control' else mode
def select_index(mode,blocks):return int(np.argmin(blocks[0][metric(mode)]))
def guard_accept(mode,blocks):return bool(blocks and blocks[0][metric(mode)][1]<blocks[0][metric(mode)][0])
def reference_select(mode,blocks):return min(range(len(blocks[0]['ce'])),key=lambda j:(blocks[0][metric(mode)][j],j))
def cpu_audit():
 rng=np.random.default_rng(1390000)
 for _ in range(1000):
  blocks=[{k:rng.integers(0,6,7).astype(float).tolist() for k in ['ce','softplus','sigmoid']}]
  for mode in MODES:
   assert select_index(mode,blocks)==reference_select(mode,blocks)
   assert guard_accept(mode,blocks)==(blocks[0][metric(mode)][1]<blocks[0][metric(mode)][0])
 return dict(passed=True,cases=2000)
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
 shutil.copy2(HERE/'E139_SOFTPLUS_ORDER_PROTOCOL.md',src)
 old=HERE/'results/e134-v60-20260925';assert read(old/'INTEGRITY_AUDIT.json')['passed'];original=read(old/'input_hashes.json');refs={}
 for unit in range(6):
  v=original[f's{unit//2}'];p=old/'inputs'/v['copy'];assert sha(p)==v['sha256'] and sha(Path(v['path']))==v['sha256'];name=f's{unit}.pt';shutil.copy2(p,inp/name);refs[f'u{unit}']=dict(v,copy=name,parent_seed=unit//2,data_order=unit%2)
 discovery=HERE/'results/e138-v60-20260925';assert read(discovery/'INTEGRITY_AUDIT.json')['passed'];assert sha(HERE/'margin_decision_evaluator.py')==read(discovery/'source_hashes.json')['margin_decision_evaluator.py'];p=discovery/'summary.json';assert sha(p)==read(discovery/'archive_manifest.json')[str(p.relative_to(HERE.parent))];shutil.copy2(p,inp/'E138_discovery.json');dump(R/'discovery_hash.json',dict(path=str(p),copy='E138_discovery.json',sha256=sha(p)))
 for n in ['moment_vector_engine.py','forward_coordinate_engine_v2.py','experiment_v59.py','diagnose_v60_e127.py']:
  assert sha(HERE/n)==read(old/'source_hashes.json')[n]
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()});dump(R/'CPU_AUDIT.json',cpu_audit());dump(R/'MARGIN_CPU_AUDIT.json',audit_scores())

def restore(es,cp):
 for e,v in zip(es,cp['evidence']):
  e.first.copy_(v['first']);e.second.copy_(v['second']);e.t=v['t'];assert torch.equal(e.first.cpu(),v['first']) and torch.equal(e.second.cpu(),v['second']) and e.t==v['t']
@torch.no_grad()
def preflight(es,cp,data):
 c,s=cp['codes'].cuda(),cp['scales'].cuda();x,y=data[0];rng=np.random.default_rng(1391000);expected=[];restore(es,cp)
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
 out=R/'runs'/f'u{seed}'/mode;out.mkdir(parents=True);prep=time.perf_counter();restore(es,cp);c,s=cp['codes'].cuda(),cp['scales'].cuda();fixed=s.clone();x,y=data[0];dr=np.random.default_rng(1395000+seed);vr=np.random.default_rng(1396000+seed)
 cfg=dict(seed=seed,parent_seed=seed//2,data_order=seed%2,mode=mode,seconds=30,proposal_batch=8192,scoring_chunk=256,data_seed=1395000+seed,statistics='carry',primary='terminal_accuracy',test_evaluations=0);dump(out/'config.json',cfg)
 def val():
  ls,pr=ev.full(c,s,*data[1]);return stats(ls,pr,data[1][1].cpu().numpy())
 v=val();legacy=evaluate_activation(c,s,data[1],'relu');assert v['accuracy']==legacy['accuracy'] and abs(v['loss']-legacy['loss'])<1e-6;assert v['accuracy']==cp['validation']['accuracy'] and abs(v['loss']-cp['validation']['loss'])<1e-6;step=accepted=changes=score_examples=0;best=v['loss'];beststep=0;metrics=[];gradients={};first_arrays={}
 def save(name,elapsed):checkpoint(out/name,c,s,cfg,step,validation=v,seconds=elapsed,evidence=[e.state_dict() for e in es],data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
 save('initial.pt',0);save('best_ce.pt',0);prep=time.perf_counter()-prep;start=time.perf_counter();last_eval=0
 def record(elapsed):
  row=dict(step=step,seconds=elapsed,accuracy=v['accuracy'],loss=v['loss'],accepted=accepted,changes=changes,scoring_examples=score_examples);metrics.append(row);dump(out/'metrics.json',metrics);dump(R/'RUNNING.json',dict(status='training',pid=os.getpid(),seed=seed,parent_seed=seed//2,data_order=seed%2,mode=mode,**row))
 record(0)
 with (out/'steps.jsonl').open('w') as log:
  while True:
   step+=1;l=(step-1)%16;pi,si,gi=dr.choice(len(x),3*8192,replace=False).reshape(3,8192);e=es[l];base=c[OFF[l]:OFF[l+1]];actual=e.propose(c,s,x[pi],y[pi],vr).clone();score=e.first/(1-.9**e.t)/((e.second/(1-.99**e.t)).sqrt()+1e-8);offset=offset_for(mode,step);targets=[base.clone()]+ranked(base,score,offset=offset)
   if offset==0:assert torch.equal(torch.stack(targets),actual)
   gradients[f'g{step}']=e.gradient.cpu().numpy().copy();gradients[f'q{step}']=score.cpu().numpy().copy()
   def score_batch(zs,ids,name):
    nonlocal score_examples
    ce=[];softplus=[];sigmoid=[];errors=[]
    for j,z in enumerate(zs):
     cc=c.clone();cc[OFF[l]:OFF[l+1]]=z;all_scores,pr=ev.scores(cc,s,x[ids],y[ids]);ls=all_scores[:,0];ce.append(float(ls.astype(float).mean()));softplus.append(float(all_scores[:,1].astype(float).mean()));sigmoid.append(float(all_scores[:,2].astype(float).mean()));errors.append(int((pr!=y[ids].cpu().numpy()).sum()));score_examples+=len(ids)
     if step==1:first_arrays[f'{name}_loss_{j}']=ls;first_arrays[f'{name}_pred_{j}']=pr;first_arrays[f'{name}_scores_{j}']=all_scores
    if step==1:first_arrays[f'{name}_ids']=ids.copy()
    return dict(ce=ce,softplus=softplus,sigmoid=sigmoid,errors=errors)
   sb=[score_batch(targets,si,'S1')]
   j=select_index(mode,sb);assert j==reference_select(mode,sb);local=targets[j];ci=torch.nonzero(local!=base).flatten();gb=[]
   if len(ci):
    gb=[score_batch([base,local],gi,'G1')]
   take=bool(len(ci) and guard_accept(mode,gb));idx=ci+int(OFF[l]);values=local[ci].clone();assert len(ci)<=32 and bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all())
   if take:c[idx]=values;accepted+=1;changes+=len(ci)
   rec=dict(step=step,layer=l,offset=offset,selected=j,selection=sb,guard=gb,indices=idx.cpu().tolist(),values=values.cpu().tolist(),accepted=take,scoring_examples=8192*(len(targets)*len(sb)+2*len(gb)));log.write(json.dumps(rec)+'\n');log.flush();assert torch.equal(s,fixed);torch.cuda.synchronize();elapsed=time.perf_counter()-start
   if elapsed-last_eval>=10 or step in [16,32] or elapsed>=30:
    v=val()
    if v['loss']<best-1e-7:best=v['loss'];beststep=step;save('best_ce.pt',elapsed)
    record(elapsed);save('latest.pt',elapsed);last_eval=elapsed
    if step in [16,32]:save(f'step{step}.pt',elapsed)
   if elapsed>=30:break
  save('last.pt',time.perf_counter()-start)
 loop=time.perf_counter()-start;np.savez_compressed(out/'gradients.npz',**gradients);np.savez_compressed(out/'first_step.npz',**first_arrays)
 result=dict(status='complete',seed=seed,parent_seed=seed//2,data_order=seed%2,mode=mode,steps=step,accepted=accepted,changes=changes,scoring_examples=score_examples,loop_seconds=loop,preparation_seconds=prep,parent_validation=cp['validation'],final_validation=v,best_step=beststep,best_validation=torch.load(out/'best_ce.pt',map_location='cpu',weights_only=False)['validation'],step32_validation=torch.load(out/'step32.pt',map_location='cpu',weights_only=False)['validation'] if (out/'step32.pt').exists() else None,step16_validation=torch.load(out/'step16.pt',map_location='cpu',weights_only=False)['validation'] if (out/'step16.pt').exists() else None)
 dump(out/'summary.json',result);print('E139 RUN',seed,mode,'steps',step,'accepted',accepted,'accuracy',v['accuracy'],flush=True)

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
 discovery=read(R/'discovery_hash.json');assert sha(R/'inputs'/discovery['copy'])==discovery['sha256']
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for v in read(R/'input_hashes.json').values():assert sha(R/'inputs'/v['copy'])==v['sha256'] and sha(Path(v['path']))==v['sha256']
 for seed in range(6):
  parent=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);s=parent['scales'];_,pr=alt.full(parent['codes'].cuda(),s.cuda(),*data[1]);parent_alt=float((pr==data[1][1].cpu().numpy()).mean())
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
    score_name='ce' if mode=='control' else mode;take=bool(len(idx) and gs and gs[0][score_name][1]<gs[0][score_name][0])
    assert take==r['accepted']
    if take:c[idx]=torch.as_tensor(r['values'],dtype=torch.int8);accepted+=1;changes+=len(idx)
    a=es[l];g=torch.from_numpy(gr[f'g{step}']);a['first'].mul_(.9).add_(g,alpha=.1);a['second'].mul_(.99).addcmul_(g,g,value=.01);a['t']+=1;check(step);scoring+=r['scoring_examples']
   gr.close();assert (len(steps),accepted,changes,scoring)==tuple(summary[k] for k in ['steps','accepted','changes','scoring_examples'])
   metrics=read(out/'metrics.json');best=metrics[0]
   for m in metrics[1:]:
    if m['loss']<best['loss']-1e-7:best=m
   assert best['step']==summary['best_step']==cps['best_ce']['step'];assert best['loss']==summary['best_validation']['loss'];assert metrics[-1]['seconds']>=30 and metrics[-1]['step']==len(steps)
   with np.load(out/'first_step.npz') as f:
    r=steps[0];parent_codes=parent['codes'].clone();target0=numpy_targets(parent_codes[:OFF[1]].numpy(),np.load(out/'gradients.npz')['q1'],mode,1)
    for prefix,blocks in [('S',r['selection']),('G',r['guard'])]:
     for bi,block in enumerate(blocks,1):
      name=f'{prefix}{bi}';labels=data[0][1][f[name+'_ids']].cpu().numpy()
      for j in range(len(block['ce'])):
       assert float(f[f'{name}_loss_{j}'].astype(float).mean())==block['ce'][j] and int((f[f'{name}_pred_{j}']!=labels).sum())==block['errors'][j]
       for col,keyname in enumerate(['ce','softplus','sigmoid']):assert float(f[f'{name}_scores_{j}'][:,col].astype(float).mean())==block[keyname][j]
       which=j if prefix=='S' else (0 if j==0 else r['selected']);cc=parent_codes.clone();cc[:OFF[1]]=torch.from_numpy(target0[which]);ids=f[name+'_ids'];aa,bb=ev.scores(cc.cuda(),s.cuda(),data[0][0][ids],data[0][1][ids],independent=True);assert np.array_equal(aa,f[f'{name}_scores_{j}']) and np.array_equal(bb,f[f'{name}_pred_{j}'])
   ls,pr=ev.full(c.cuda(),s.cuda(),*data[1]);v=stats(ls,pr,data[1][1].cpu().numpy());assert v==summary['final_validation'];la,pa=alt.full(c.cuda(),s.cuda(),*data[1]);summary['alternate_validation']=stats(la,pa,data[1][1].cpu().numpy());summary['alternate_parent_accuracy']=parent_alt;rows.append(summary)
 comparisons=[]
 for mode,control in [(m,'control') for m in MODES[1:]]:
  ds=[]
  for seed in range(6):
   a=next(r for r in rows if r['seed']==seed and r['mode']==mode);b=next(r for r in rows if r['seed']==seed and r['mode']==control)
   ds.append(dict(seed=seed,parent_seed=seed//2,data_order=seed%2,accuracy_pp=100*(a['final_validation']['accuracy']-b['final_validation']['accuracy']),parent_pp=100*(a['final_validation']['accuracy']-a['parent_validation']['accuracy']),ce_delta=a['final_validation']['loss']-b['final_validation']['loss'],alternate_pp=100*(a['alternate_validation']['accuracy']-b['alternate_validation']['accuracy']),alternate_parent_pp=100*(a['alternate_validation']['accuracy']-a['alternate_parent_accuracy']),step32_pp=100*(a['step32_validation']['accuracy']-b['step32_validation']['accuracy']) if a['step32_validation'] and b['step32_validation'] else None,step16_pp=100*(a['step16_validation']['accuracy']-b['step16_validation']['accuracy']) if a['step16_validation'] and b['step16_validation'] else None))
  passed=lambda k,p:np.mean([d[k] for d in ds])>=.04-1e-9 and all(d[k]>=-1e-9 for d in ds) and np.mean([d[p] for d in ds])>=-1e-9
  primary=bool(passed('accuracy_pp','parent_pp'));alternate=bool(passed('alternate_pp','alternate_parent_pp'));comparisons.append(dict(mode=mode,control=control,differences=ds,mean_accuracy_pp=float(np.mean([d['accuracy_pp'] for d in ds])),mean_alternate_pp=float(np.mean([d['alternate_pp'] for d in ds])),parent_mean_accuracy_pp={str(p):float(np.mean([d['accuracy_pp'] for d in ds if d['parent_seed']==p])) for p in [0,1,2]},worsened_pairs=sum(d['accuracy_pp'] < -1e-9 for d in ds),primary_passed=primary,alternate_passed=alternate,confirmation_candidate=primary and alternate))
 dump(R/'summary.json',dict(status='complete',runs=rows,comparisons=comparisons,test_evaluations=0,adopted=False));dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,runs=12,all_checkpoint_replay=True,margin_metrics_numpy_verified=True,ema_and_t_verified=True,candidate_cpu_enumeration=True,selection_guard_verified=True,first_step_example_reduction=True,terminal_validation_remeasured=True,source_input_hashes_verified=True,audit_and_terminal_shape_seconds=time.perf_counter()-started));write_report(rows,comparisons)
 dump(R/'FINAL_STATUS.json',dict(status='complete',runs=12,confirmation_candidates=[r['mode'] for r in comparisons if r['control']=='control' and r['confirmation_candidate']],test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete',runs=12));archive()

def write_report(rows,comparisons):
 r=comparisons[0];lines=['# E139：softplus採否の抽出順確認','','元の感度終端親3seed×新しい抽出順2通り、control/softplus各30秒、12run。E138の発見結果は別扱い。初期化seedは3つであり6つではない。主は固定終端精度、CE改善は条件にしない。','','|親seed|抽出順|精度差pp|別形状差pp|親比差pp|CE差|16step差pp|32step差pp|','|---:|---:|---:|---:|---:|---:|---:|---:|']
 for d in r['differences']:lines.append(f"|{d['parent_seed']}|{d['data_order']}|{d['accuracy_pp']:+.3f}|{d['alternate_pp']:+.3f}|{d['parent_pp']:+.3f}|{d['ce_delta']:+.9f}|{d['step16_pp']}|{d['step32_pp']}|")
 lines+=['',f"平均精度差{r['mean_accuracy_pp']:+.4f}pp、別形状{r['mean_alternate_pp']:+.4f}pp、悪化{r['worsened_pairs']}/6組。主基準{r['primary_passed']}、別形状基準{r['alternate_passed']}。",'',f"親別平均差pp：{r['parent_mean_accuracy_pp']}",'','再現基準：平均+.04pp以上・全6組非悪化・親比平均非負を主/別形状両方で要求。利用済み親の抽出順確認で、長期採用確定ではない。','','|親seed|抽出順|方式|終端精度%|終端CE|CE-best精度%|steps|採択|変更数|時計秒|','|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
 for a in rows:lines.append(f"|{a['parent_seed']}|{a['data_order']}|{a['mode']}|{100*a['final_validation']['accuracy']:.2f}|{a['final_validation']['loss']:.9f}|{100*a['best_validation']['accuracy']:.2f}|{a['steps']}|{a['accepted']}|{a['changes']}|{a['loop_seconds']:.2f}|")
 lines+=['','E138参考：softplusの初回差+.10/+.02/+.10pp、平均+.0733pp、別形状+.0667pp。今回平均に混ぜない。','','提案CE感度/通常nested7/保存RMS・採否chunk256共通、全方式で3指標を同時計算。採否だけCEとsoftplus負marginで異なる。全step計算/保存/validationを時計内に含め、準備/事前監査/最終監査は別計上。','','親hash/保存値・全層graph/eager/EMA復元・CPU候補列挙・全checkpoint再構成・指標別採否・初回SG全例の独立NumPy計算・終端再評価・ソースhashを監査。test/長期自動実行なし。一次結果tdt_mnist/results/e139-v60-20260925/。']
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E139_softplus採否の抽出順確認.md').write_text(body)
def archive():
 report=HERE.parent/'doc/TDT-v6.0_E139_softplus採否の抽出順確認.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E139_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E139 COMPLETE, archive verified',flush=True)
@torch.no_grad()
def main():
 freeze();setup(0);t=time.perf_counter();data=datasets();ev=MarginEvaluator(256);alt=Evaluator(8192);dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_evaluator_seconds=time.perf_counter()-t))
 for seed in range(6):
  dump(R/'RUNNING.json',dict(status='preflight',seed=seed,pid=os.getpid()));t=time.perf_counter();pool=torch.cuda.graph_pool_handle();es=[MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in range(16)];cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);a=preflight(es,cp,data);ev.scores(cp['codes'].cuda(),cp['scales'].cuda(),data[0][0][:8192],data[0][1][:8192],independent=True);a['real_model_margin_numpy_verified']=True;a['preparation_and_audit_seconds']=time.perf_counter()-t;dump(R/f'SEED_PREFLIGHT-s{seed}.json',a)
  order=MODES if seed%2==0 else list(reversed(MODES))
  for mode in order:train(seed,mode,cp,es,ev,data)
  del es;gc.collect();torch.cuda.empty_cache()
 dump(R/'RUNNING.json',dict(status='final_audit',pid=os.getpid()));audit_and_finish(ev,alt,data)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
