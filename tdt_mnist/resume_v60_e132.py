"""Explicit E132 recovery from a verified committed checkpoint; original sources unchanged."""
import fcntl
from train_v60_e132 import *
from datetime import datetime,timezone
HISTORY=R/'resume_history'/'resume-20260924-01'
@torch.no_grad()
def resume_partial(mode,data):
 out=R/'runs'/mode;setup(0);t=time.perf_counter();cfg=read(out/'config.json');sts=cfg['stages'];ck=torch.load(out/'latest.pt',map_location='cpu',weights_only=False);sid=ck['stage'];st=sts[sid]
 assert mode=='direct_control' and st['kind']=='direct' and sid==len(sts)-1
 es,sel,guard,pool=build(st);c,s=ck['codes'].cuda(),ck['scales'].cuda();fixed=s.clone();x,y=data[0];assert all(a is None for a in ck['evidence'])
 dr=np.random.default_rng();vr=np.random.default_rng();dr.bit_generator.state=ck['data_rng'];vr.bit_generator.state=ck['direction_rng']
 for rng,key in [(dr,'data_rng'),(vr,'direction_rng')]:
  test=np.random.default_rng();test.bit_generator.state=ck[key];saved=rng.bit_generator.state;assert np.array_equal(rng.integers(0,2**31,size=128),test.integers(0,2**31,size=128));rng.bit_generator.state=saved
 assert dr.bit_generator.state==ck['data_rng'] and vr.bit_generator.state==ck['direction_rng']
 v=evaluate_activation(c,s,data[1],'relu');assert v['accuracy']==ck['validation']['accuracy'] and abs(v['loss']-ck['validation']['loss'])<1e-7
 bc=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate_activation(bc['codes'],bc['scales'],data[1],'relu');assert bv['accuracy']==bc['validation']['accuracy'] and abs(bv['loss']-bc['validation']['loss'])<1e-7
 best=bc['validation']['loss'];beststep=bc['step'];step=ck['step'];offset=ck['seconds'];last_eval=offset
 prior=list(csv.DictReader((out/'metrics.csv').open()))[-1];assert int(prior['step'])==step and float(prior['seconds'])==offset
 accepted=int(prior['accepted']);changes=int(prior['changes']);work=int(prior['work']);assert abs(float(prior['best_loss'])-best)<1e-12
 def save(name,elapsed):
  checkpoint(out/name,c,s,cfg,step,validation=v,seconds=elapsed,stage=sid,evidence=[e.state_dict() if hasattr(e,'state_dict') else None for e in es],data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
 sync();resume_prep=time.perf_counter()-t;prep=None;costs=[dict(stage=i,seconds=None,note='Not persisted before interruption') for i in range(1,sid+1)]
 dump(HISTORY/'RESTORE_AUDIT.json',dict(passed=True,step=step,stage=sid,offset_seconds=offset,remaining_seconds=LIMIT-offset,validation=v,best_validation=bv,rng_roundtrip=True,restoration_seconds=resume_prep))
 start=time.perf_counter()-offset
 with (out/'metrics.csv').open('a') as f,(out/'steps.jsonl').open('a') as sf:
  fields=['step','seconds','stage','batch','accuracy','loss','best_loss','accepted','changes','work'];w=csv.DictWriter(f,fields)
  def record(elapsed):
   row=dict(step=step,seconds=elapsed,stage=sid,batch=st['batch'],accuracy=v['accuracy'],loss=v['loss'],best_loss=best,accepted=accepted,changes=changes,work=work);w.writerow(row);f.flush();sf.flush();dump(out/'progress.json',row);dump(R/'RUNNING.json',dict(status='training',pid=os.getpid(),mode=mode,**row))
  dump(R/'RUNNING.json',dict(status='training',pid=os.getpid(),mode=mode,resumed=True,step=step,seconds=offset,stage=sid,validation=v))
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
 dump(out/'summary.json',dict(status='complete',config=cfg,best_step=beststep,best_validation=torch.load(out/'best.pt',map_location='cpu',weights_only=False)['validation'],final_validation=v,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=time.perf_counter()-start,preparation_seconds=prep,resume_preparation_seconds=resume_prep,uncommitted_previous_work_seconds=None,resume_history=str(HISTORY.relative_to(R)),stage_costs=costs,test_evaluations=0));del es,sel,guard,pool;gc.collect();torch.cuda.empty_cache()
def preserve_and_check():
 for n,h in read(R/'source_hashes.json').items():
  assert sha(R/'sources'/n)==h
  if (HERE/n).exists():assert sha(HERE/n)==h,('Live source changed',n)
 for n,h in read(R/'input_hashes.json').items():assert sha(R/n)==h
 assert read(R/'PREFLIGHT.json')['passed'];assert not (R/'FINAL_STATUS.json').exists()
 HISTORY.mkdir(parents=True,exist_ok=False);out=R/'runs/direct_control';backup=HISTORY/'original_run';backup.mkdir()
 for p in out.iterdir():
  if p.is_file():shutil.copy2(p,backup/p.name)
 for n in ['RUNNING.json','INTERRUPTION.json','LAUNCH.json']:
  if (R/n).exists():shutil.copy2(R/n,HISTORY/n)
 if Path('/tmp/e132-run.log').exists():shutil.copy2('/tmp/e132-run.log',HISTORY/'original_run.log')
 for n in ['resume_v60_e132.py','E132_RESUME_NOTE.md']:shutil.copy2(HERE/n,HISTORY/n)
 dump(HISTORY/'preserved_hashes.json',{str(p.relative_to(HISTORY)):sha(p) for p in HISTORY.rglob('*') if p.is_file()})
 ck=torch.load(backup/'latest.pt',map_location='cpu',weights_only=False);best=torch.load(backup/'best.pt',map_location='cpu',weights_only=False);assert ck['step']==32742 and ck['seconds']==3036.1745990840136 and best['step']<=ck['step']
 c0,sc=initial(0);assert torch.equal(sc,ck['scales']);codes=c0.numpy().copy();accepted=changes=work=0;keep=[];suffix=[]
 for line in (backup/'steps.jsonl').read_text().splitlines(keepends=True):
  try:r=json.loads(line)
  except json.JSONDecodeError:suffix.append(line);continue
  if r['step']>ck['step']:suffix.append(line);continue
  assert r['step']==len(keep)+1;keep.append(line);ix=np.array(r['indices'],dtype=int);v=np.array(r['values'],dtype=np.int8);n=len(ix);st=ck['config']['stages'][r['stage']];l=(r['step']-1)%16
  assert r['group']==[l] and np.all((ix>=OFF[l])&(ix<OFF[l+1]));assert len(set(ix))==n and n<=r['k']==KS[int(np.argmin(r['selection_losses']))];assert np.all(np.abs(v)<=1) and np.all(np.abs(v.astype(int)-codes[ix])==1)
  take=bool(n and r['guard_losses'][1]<r['guard_losses'][0]);assert take==r['accepted']
  if take:codes[ix]=v;accepted+=1;changes+=n
  b=st['batch'];work+=b*16+129*b*(15-l)+7*b*16+(2*b*16 if n else 0)
  if r['step']==best['step']:assert np.array_equal(codes,best['codes'].numpy())
 assert len(keep)==ck['step'] and np.array_equal(codes,ck['codes'].numpy())
 metrics=list(csv.DictReader((backup/'metrics.csv').open()));valid=[r for r in metrics if int(r['step'])<=ck['step'] and float(r['seconds'])<=ck['seconds']];last=valid[-1]
 assert int(last['step'])==ck['step'] and float(last['seconds'])==ck['seconds'];assert (accepted,changes,work)==tuple(int(last[k]) for k in ['accepted','changes','work'])
 assert float(last['accuracy'])==ck['validation']['accuracy'] and float(last['loss'])==ck['validation']['loss']
 dump(HISTORY/'PREFIX_AUDIT.json',dict(passed=True,checkpoint_step=ck['step'],verified_steps=len(keep),uncommitted_log_lines=len(suffix),accepted=accepted,changes=changes,work=work,checkpoint_sha256=sha(backup/'latest.pt')))
 # Inputs are preserved and fully verified before modifying active append-only logs.
 (HISTORY/'uncommitted_steps.jsonl').write_text(''.join(suffix));(out/'steps.jsonl').write_text(''.join(keep))
 with (out/'metrics.csv').open('w') as f:
  w=csv.DictWriter(f,list(metrics[0]));w.writeheader();w.writerows(valid)
 dump(R/'RESUME.json',dict(status='restoring',pid=os.getpid(),session='tdt-e132/e132',history=str(HISTORY.relative_to(R)),started_at=datetime.now(timezone.utc).isoformat()))
@torch.no_grad()
def resume_main():
 with (R/'.resume.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  preserve_and_check();setup(0);t=time.perf_counter();data=datasets();dump(HISTORY/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_seconds=time.perf_counter()-t))
  resume_partial('direct_control',data)
  for mode in MODES[1:]:train(mode,data)
  dump(R/'RESUME.json',dict(status='training_finished_pending_final_audit',pid=os.getpid(),history=str(HISTORY.relative_to(R))))
  finish()
if __name__=='__main__':
 try:resume_main()
 except BaseException:
  dump(R/'RESUME_FAILURE.json',dict(status='failed',pid=os.getpid(),traceback=traceback.format_exc()));raise
