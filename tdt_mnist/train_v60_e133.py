"""E133 fixed-hour confirmation on additional initialization seeds."""
from train_v60_e132 import *
from diagnose_v60_e133 import diagnose
from finish_v60_e133 import finish_e133
import fcntl
R=HERE/'results/e133-v60-20260924'
MODES=['direct_control','e62_memory','moment_control','e104_initial_pooled']
@torch.no_grad()
def train(mode,data,seed):
 out=R/'runs'/f's{seed}'/mode;out.mkdir(parents=True);setup(seed);t=time.perf_counter();sts=stages(mode);sid=0;st=sts[0];es,sel,guard,pool=build(st);c,s=initial(seed);c,s=c.cuda(),s.cuda();fixed=s.clone();x,y=data[0]
 cfg=dict(experiment='E133',mode=mode,seed=seed,seconds=LIMIT,stages=sts,original_initialization=True,data_seed=1325000+seed,direction_seed=1326000+seed,test_evaluations=0);dump(out/'config.json',cfg)
 e=es[0];e.load(c,s,x[:st['batch']],y[:st['batch']],np.random.default_rng(1330000));e.graph.replay();aa,gg=e.output.clone(),e.gradient.clone();ab,gb=e.run();assert torch.equal(aa,ab) and torch.equal(gg,gb);dump(out/'INITIAL_GRAPH_AUDIT.json',dict(passed=True,layer=0,graph_eager_exact=True));del aa,gg,ab,gb,e
 dr=np.random.default_rng(1325000+seed);vr=np.random.default_rng(1326000+seed);v=evaluate_activation(c,s,data[1],'relu');best=v['loss'];beststep=0;step=accepted=changes=work=0;last_eval=0
 def save(name,elapsed):
  checkpoint(out/name,c,s,cfg,step,validation=v,seconds=elapsed,stage=sid,evidence=[e.state_dict() if hasattr(e,'state_dict') else None for e in es],data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
 save('initial.pt',0);save('best.pt',0);sync();prep=time.perf_counter()-t;start=time.perf_counter();costs=[]
 with (out/'metrics.csv').open('w') as f,(out/'steps.jsonl').open('w') as sf:
  fields=['step','seconds','stage','batch','accuracy','loss','best_loss','accepted','changes','work'];w=csv.DictWriter(f,fields);w.writeheader()
  def record(elapsed):
   row=dict(step=step,seconds=elapsed,stage=sid,batch=st['batch'],accuracy=v['accuracy'],loss=v['loss'],best_loss=best,accepted=accepted,changes=changes,work=work);w.writerow(row);f.flush();sf.flush();dump(out/'progress.json',row);dump(R/'RUNNING.json',dict(status='training',pid=os.getpid(),mode=mode,seed=seed,**row))
  record(0)
  while True:
   elapsed=time.perf_counter()-start
   if sid+1<len(sts) and elapsed>=sts[sid+1]['start']:
    v=evaluate_activation(c,s,data[1],'relu')
    if v['loss']<best-1e-7:best=v['loss'];beststep=step;save('best.pt',elapsed)
    record(elapsed);last_eval=elapsed
    save(f'stage-{sid}-end.pt',elapsed);state=[e.state_dict() if hasattr(e,'state_dict') else None for e in es]
    if step:del targets,base,local
    del es,sel,guard,pool;gc.collect();torch.cuda.empty_cache();sid+=1;st=sts[sid];tb=time.perf_counter();es,sel,guard,pool=build(st)
    if st['carry']:
     for e,a in zip(es,state):
      e.first.copy_(a['first']);e.second.copy_(a['second']);e.t=a['t'];assert torch.equal(e.first.cpu(),a['first']) and torch.equal(e.second.cpu(),a['second']) and e.t==a['t']
    del state;sync();costs.append(dict(stage=sid,seconds=time.perf_counter()-tb));save(f'stage-{sid}-start.pt',time.perf_counter()-start);print('E133 STAGE',mode,sid,st,flush=True)
   step+=1;b=st['batch'];ids=dr.choice(len(x),3*b,replace=False);pi,si,gi=ids.reshape(3,b);group=GROUPS[(step-1)%len(GROUPS)] if st['kind']=='pooled' else [(step-1)%16]
   if st['kind']=='pooled':ix,targets=propose(es,c,s,x[pi],y[pi],vr,group,'pooled')
   else:
    l=group[0];ix=np.arange(OFF[l],OFF[l+1]);targets=es[l].propose(c,s,x[pi],y[pi],vr)
   base=c[ix];ls=sel.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(ls.argmin());local=targets[k];ci=torch.nonzero(local!=base).flatten();n=len(ci)
   assert n<=KS[k] and bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all())
   rec=dict(step=step,stage=sid,group=list(group),indices=np.asarray(ix)[ci.cpu().numpy()].tolist(),values=local[ci].cpu().tolist(),selection_losses=ls.tolist(),k=KS[k],accepted=False)
   work+=sum(b*16+(129*b*(15-l) if st['kind'] in ['direct','memory'] else 2*SHAPES[l][0]*b*(15-l)) for l in group)+7*b*16
   if n:
    gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*b*16;rec['guard_losses']=gl.tolist()
    if gl[1]<gl[0]:c[ix]=local;accepted+=1;changes+=n;rec['accepted']=True
   sf.write(json.dumps(rec)+'\n');assert torch.equal(s,fixed);sync();elapsed=time.perf_counter()-start;boundary=sid+1<len(sts) and elapsed>=sts[sid+1]['start']
   if elapsed-last_eval>=30 or boundary or elapsed>=LIMIT:
    v=evaluate_activation(c,s,data[1],'relu')
    if v['loss']<best-1e-7:best=v['loss'];beststep=step;save('best.pt',elapsed)
    record(elapsed);save('latest.pt',elapsed);last_eval=elapsed;print('E133',mode,round(elapsed,1),v,'bestCE',best,flush=True)
   if elapsed>=LIMIT:break
  save('last.pt',time.perf_counter()-start)
 dump(out/'summary.json',dict(status='complete',config=cfg,best_step=beststep,best_validation=torch.load(out/'best.pt',map_location='cpu',weights_only=False)['validation'],final_validation=v,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=time.perf_counter()-start,preparation_seconds=prep,stage_costs=costs,test_evaluations=0));del es,sel,guard,pool;gc.collect();torch.cuda.empty_cache()
def freeze():
 R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();todo=['train_v60_e133'];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');body=p.read_text();shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(body)):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 for n in ['E133_CONFIRMATION_PROTOCOL.md','E132_LONG_PROTOCOL.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:shutil.copy2(HERE/n,src/n)
 old=HERE/'results/e132-v60-20260924';assert read(old/'FINAL_STATUS.json')['status']=='complete';assert read(old/'INTEGRITY_AUDIT.json')['passed']
 # Imported numerical kernels must match E132's frozen and audited implementations.
 for n,h in read(old/'source_hashes.json').items():
  if n.endswith('.py'):assert sha(HERE/n)==h
 manifest=read(old/'archive_manifest.json');inp=R/'inputs';inp.mkdir()
 for mode in ['moment_control','e104_initial_pooled','e66_batch2048']:
  for point in ['last','best']:
   p=old/'runs'/mode/(point+'.pt');assert sha(p)==manifest[str(p.relative_to(HERE.parent))];shutil.copy2(p,inp/f'{mode}-{point}.pt')
 for n in ['PREFLIGHT.json','INTEGRITY_AUDIT.json','summary.json','source_hashes.json']:shutil.copy2(old/n,inp/('E132_'+n))
 shutil.copytree(old/'audits',inp/'E132_audits')
 dump(R/'PREFLIGHT_REFERENCE.json',dict(passed=True,source_experiment='E132',source_preflight=read(old/'PREFLIGHT.json'),kernel_hashes_identical=True,note='Reference audit reused, not a new full-stage numerical measurement'))
 dump(R/'input_hashes.json',{str(p.relative_to(R)):sha(p) for p in inp.rglob('*') if p.is_file()});dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
@torch.no_grad()
def main_e133():
 freeze()
 with (R/'.run.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);setup(0);t=time.perf_counter();data=datasets();dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_seconds=time.perf_counter()-t));dump(R/'RUNNING.json',dict(status='seed0_diagnostics',pid=os.getpid()))
  paths={p.stem:p for p in (R/'inputs').glob('*.pt')};diagnose(R,0,paths,data,[256,1024,8192])
  for seed in [1,2]:
   order=['e62_memory','direct_control','e104_initial_pooled','moment_control'] if seed==1 else MODES
   for mode in order:train(mode,data,seed)
   paths={f'{m}-{p}':R/'runs'/f's{seed}'/m/(p+'.pt') for m in ['moment_control','e104_initial_pooled'] for p in ['last','best']}
   dump(R/'RUNNING.json',dict(status='seed_diagnostics',seed=seed,pid=os.getpid()));diagnose(R,seed,paths,data,[256])
  dump(R/'RUNNING.json',dict(status='final_audit',pid=os.getpid()));finish_e133()
if __name__=='__main__':
 try:main_e133()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',pid=os.getpid(),traceback=traceback.format_exc()))
  raise
