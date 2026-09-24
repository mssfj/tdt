"""Frozen one-hour runs from original initialization; independently audited on completion."""
import ast,csv,gc,hashlib,json,os,shutil,time,traceback
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,checkpoint,dump
from activation_evaluator import ActivationEvaluator,evaluate_activation
from moment_vector_engine import MomentVectorEngine
from suffix_direct_engine_v4 import DirectEngine
from memory_direct_engine import MemoryDirectEngine
from layer_group_proposals import GROUPS,propose,KS
from audit_v60_e68 import audit as moment_audit
from audit_v60_e61 import audit as direct_audit
from audit_v60_e100 import audit as group_audit
from finish_v60_e132 import finish
R=HERE/'results/e132-v60-20260924';LIMIT=3600
MODES=['direct_control','e62_memory','moment_control','e66_batch2048','e104_initial_pooled']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sync():torch.cuda.synchronize()
def stages(mode):
 if mode in ['direct_control','e62_memory']:
  return [dict(start=0,batch=128,radius=.05,kind='direct',carry=False),dict(start=30,batch=2048,radius=.05,kind='memory' if mode=='e62_memory' else 'direct',carry=False),dict(start=900,batch=8192,radius=.01,kind='memory' if mode=='e62_memory' else 'direct',carry=False)]
 return [dict(start=0,batch=128,radius=.05,kind='pooled' if mode=='e104_initial_pooled' else 'moment',carry=False),dict(start=30,batch=512,radius=.05,kind='moment',carry=False),dict(start=60,batch=2048 if mode=='e66_batch2048' else 512,radius=.05,kind='moment',carry=True),dict(start=900,batch=8192,radius=.01,kind='moment',carry=False)]
def build(st):
 pool=torch.cuda.graph_pool_handle();es=[]
 for l in range(16):
  kw=dict(batch=st['batch'],activation='relu',pool=pool)
  if st['kind']=='memory':e=MemoryDirectEngine(l,count=64,beta=.5,**kw)
  elif st['kind']=='direct':e=DirectEngine(l,count=64,**kw)
  else:e=MomentVectorEngine(l,radius=st['radius'],moment='rms',**kw)
  es.append(e)
 return es,ActivationEvaluator(7,st['batch'],activation='relu'),ActivationEvaluator(2,st['batch'],activation='relu'),pool

def snapshot():
 src=R/'sources';src.mkdir();todo=['train_v60_e132'];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');s=p.read_text();shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(s)):
   ns=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for v in ns:
    if v and (HERE/(v.split('.')[0]+'.py')).exists():todo.append(v.split('.')[0])
 for n in ['E132_LONG_PROTOCOL.md','SEARCH_BUDGET_AMENDMENT.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:shutil.copy2(HERE/n,src/n)
 inp=R/'inputs';inp.mkdir();old=HERE/'results/e131-v60-20260924'
 for n in ['summary.json','FINAL_STATUS.json','INTEGRITY_AUDIT.json']:shutil.copy2(old/n,inp/('E131_'+n))
 assert read(old/'FINAL_STATUS.json')['precision_passed']==[62,66,104]
 parent=HERE/'results/e71-v60-20260920/trajectories/s0/best.pt';shutil.copy2(parent,inp/'audit_model.pt')
 dump(R/'input_hashes.json',{str(p.relative_to(R)):sha(p) for p in inp.iterdir()});dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
def read(p):return json.loads(p.read_text())
@torch.no_grad()
def preflight(data):
 begin=time.perf_counter();pc=torch.load(R/'inputs/audit_model.pt',map_location='cpu',weights_only=False);c,s=pc['codes'].cuda(),pc['scales'].cuda();x,y=data[0]
 unique={(st['kind'],st['batch'],st['radius']) for mode in MODES for st in stages(mode)}
 for kind,b,r in sorted(unique):
  st=dict(kind=kind,batch=b,radius=r);out=R/'audits'/f'{kind}-b{b}-r{r}';out.mkdir(parents=True);es,sel,guard,pool=build(st)
  if kind in ['direct','memory']:
   direct_audit(es,sel,guard,c,s,x,y,b,False,out)
   if kind=='memory':
    for e in es:
     e.evidence.fill(np.inf);e.states.fill(3);e.seen.fill(False);z=e.propose(c,s,x[:b],y[:b],np.random.default_rng(11));assert torch.equal(z,e.output)
  elif kind=='pooled':group_audit(es,sel,guard,c,s,x,y,b,'pooled',out)
  else:moment_audit(es,sel,guard,c,s,x,y,b,False,out)
  print('E132 AUDIT',kind,b,r,'passed',flush=True);del es,sel,guard,pool;gc.collect();torch.cuda.empty_cache()
 dump(R/'PREFLIGHT.json',dict(passed=True,seconds=time.perf_counter()-begin,combinations=len(unique)))
@torch.no_grad()
def train(mode,data):
 out=R/'runs'/mode;out.mkdir(parents=True);setup(0);t=time.perf_counter();sts=stages(mode);sid=0;st=sts[0];es,sel,guard,pool=build(st);c,s=initial(0);c,s=c.cuda(),s.cuda();fixed=s.clone();x,y=data[0]
 cfg=dict(experiment='E132',mode=mode,seed=0,seconds=LIMIT,stages=sts,original_initialization=True,data_seed=1325000,direction_seed=1326000,test_evaluations=0);dump(out/'config.json',cfg)
 dr=np.random.default_rng(1325000);vr=np.random.default_rng(1326000);v=evaluate_activation(c,s,data[1],'relu');best=v['loss'];beststep=0;step=accepted=changes=work=0;last_eval=0
 def save(name,elapsed):
  checkpoint(out/name,c,s,cfg,step,validation=v,seconds=elapsed,stage=sid,evidence=[e.state_dict() if hasattr(e,'state_dict') else None for e in es],data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
 save('initial.pt',0);save('best.pt',0);sync();prep=time.perf_counter()-t;start=time.perf_counter();costs=[]
 with (out/'metrics.csv').open('w') as f,(out/'steps.jsonl').open('w') as sf:
  fields=['step','seconds','stage','batch','accuracy','loss','best_loss','accepted','changes','work'];w=csv.DictWriter(f,fields);w.writeheader()
  def record(elapsed):
   row=dict(step=step,seconds=elapsed,stage=sid,batch=st['batch'],accuracy=v['accuracy'],loss=v['loss'],best_loss=best,accepted=accepted,changes=changes,work=work);w.writerow(row);f.flush();sf.flush();dump(out/'progress.json',row);dump(R/'RUNNING.json',dict(status='training',pid=os.getpid(),mode=mode,**row))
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
    del state;sync();costs.append(dict(stage=sid,seconds=time.perf_counter()-tb));save(f'stage-{sid}-start.pt',time.perf_counter()-start);print('E132 STAGE',mode,sid,st,flush=True)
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
    record(elapsed);save('latest.pt',elapsed);last_eval=elapsed;print('E132',mode,round(elapsed,1),v,'bestCE',best,flush=True)
   if elapsed>=LIMIT:break
  save('last.pt',time.perf_counter()-start)
 dump(out/'summary.json',dict(status='complete',config=cfg,best_step=beststep,best_validation=torch.load(out/'best.pt',map_location='cpu',weights_only=False)['validation'],final_validation=v,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=time.perf_counter()-start,preparation_seconds=prep,stage_costs=costs,test_evaluations=0));del es,sel,guard,pool;gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def main():
 R.mkdir(exist_ok=False);dump(R/'RUNNING.json',dict(status='preflight',pid=os.getpid(),modes=MODES));snapshot();setup(0);t=time.perf_counter();data=datasets();dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_seconds=time.perf_counter()-t));preflight(data)
 for mode in MODES:train(mode,data)
 finish()
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',pid=os.getpid(),traceback=traceback.format_exc()))
  raise
