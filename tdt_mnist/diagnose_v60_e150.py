"""Paired conditional finite-difference proposals at four training stages."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump
from moment_vector_engine import MomentVectorEngine
from diagnose_v60_e127 import Evaluator,stats,key
from diagnose_v60_e134 import delta
from diagnose_v60_e149 import interaction
R=HERE/'results/e150-v60-20260926'
STAGES={'initial':'initial.pt','early':'stage-0-end.pt','middle':'stage-2-end.pt','late':'last.pt'}
LAYERS=[0,3,8,15]
MODES=['original_rerun','conditional']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
 R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();inp=R/'inputs';inp.mkdir();todo=[Path(__file__).stem];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(p.read_text())):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E150_CONDITIONAL_PAIR_PROTOCOL.md',src);refs={}
 for seed in range(3):
  old=HERE/('results/e132-v60-20260924' if seed==0 else 'results/e133-v60-20260924');assert read(old/'FINAL_STATUS.json')['status']=='complete' and read(old/'INTEGRITY_AUDIT.json')['passed'];manifest=read(old/'archive_manifest.json');run=old/'runs'/('moment_control' if seed==0 else f's{seed}/moment_control')
  for stage,name in STAGES.items():
   p=run/name;h=sha(p);assert h==manifest[str(p.relative_to(HERE.parent))];dest=inp/f's{seed}-{stage}.pt';shutil.copy2(p,dest);refs[dest.name]=dict(path=str(p),sha256=h)
 old=HERE/'results/e149-v60-20260926';assert read(old/'INTEGRITY_AUDIT.json')['passed']
 for n in ['moment_vector_engine.py','forward_coordinate_engine_v2.py','diagnose_v60_e127.py','experiment_v59.py']:assert sha(HERE/n)==read(old/'source_hashes.json')[n]
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})

def order_edges(base,q):
 assert np.all(np.isfinite(q));left=np.where(base>-1,-q,np.inf);right=np.where(base<1,q,np.inf);cost=np.minimum(left,right);order=np.lexsort((np.arange(len(base)),cost));direction=np.where(left<=right,-1,1)
 return [(int(i),int(direction[i])) for i in order]
def signature(a,b):return tuple(sorted([tuple(a),tuple(b)]))
def choose(base,q,a,seen):
 for rank,b in enumerate(order_edges(base,q)):
  if b[0]!=a[0] and signature(a,b) not in seen:return b,rank
 raise AssertionError('No distinct legal partner')
def reference_edges(base,q):
 choices=[]
 for i,v in enumerate(base):
  legal=[(float(q[i])*d,d) for d in [-1,1] if -1<=int(v)+d<=1];cost,d=min(legal);choices.append((cost,i,d))
 return [(i,d) for _,i,d in sorted(choices)]
def reference_choose(base,q,a,seen):
 for rank,b in enumerate(reference_edges(base,q)):
  if a[0]!=b[0] and signature(a,b) not in seen:return b,rank
 raise AssertionError('No partner')
def cpu_preflight():
 rng=np.random.default_rng(15099)
 for _ in range(200):
  base=rng.integers(-1,2,50,dtype=np.int8);q=rng.integers(-3,4,50).astype(np.float32);assert order_edges(base,q)==reference_edges(base,q);seen=set()
  for a in order_edges(base,q)[:6]:
   b,k=choose(base,q,a,seen);assert (b,k)==reference_choose(base,q,a,seen);seen.add(signature(a,b));z=base.copy();z[a[0]]+=a[1];z[b[0]]+=b[1];assert np.max(np.abs(z))<=1 and np.count_nonzero(z!=base)==2
  assert len(seen)==6
 return dict(passed=True,random_tied_cases=200,paired_cases=1200)
def batch_ids(seed,stage,layer):
 rng=np.random.default_rng(1500000+10000*seed+100*list(STAGES).index(stage)+layer);p=rng.choice(50000,8192,replace=False);remaining=np.setdiff1d(np.arange(50000),p);return p,np.stack([rng.choice(remaining,8192,replace=False) for _ in range(6)])
def cpu_moment(state,g):
 m=torch.as_tensor(state['first']).clone();v=torch.as_tensor(state['second']).clone();gg=torch.as_tensor(g);m.mul_(.9).add_(gg,alpha=.1);v.mul_(.99).addcmul_(gg,gg,value=.01);t=state['t']+1;q=m/(1-.9**t)/((v/(1-.99**t)).sqrt()+1e-8)
 return dict(first=m.numpy(),second=v.numpy(),t=t),q.numpy()
def state_of(cp,layer):
 v=cp['evidence'][layer];return dict(first=v['first'].numpy().copy(),second=v['second'].numpy().copy(),t=v['t'])
@torch.no_grad()
def measure(engine,c,s,x,y,state):
 engine.first.copy_(torch.from_numpy(state['first']));engine.second.copy_(torch.from_numpy(state['second']));engine.t=state['t'];assert torch.equal(engine.first.cpu(),torch.from_numpy(state['first'])) and torch.equal(engine.second.cpu(),torch.from_numpy(state['second']))
 torch.cuda.synchronize();start=time.perf_counter();engine.propose(c,s,x,y,np.random.default_rng(150));q=engine.first/(1-.9**engine.t)/((engine.second/(1-.99**engine.t)).sqrt()+1e-8);g=engine.gradient.cpu().numpy().copy();out=dict(first=engine.first.cpu().numpy().copy(),second=engine.second.cpu().numpy().copy(),t=engine.t);q=q.cpu().numpy().copy();torch.cuda.synchronize();elapsed=time.perf_counter()-start
 check_start=time.perf_counter();ao,ag=engine.run();assert torch.equal(ao,engine.output) and torch.equal(ag,engine.gradient);ref,rq=cpu_moment(state,g);assert ref['t']==out['t'];assert np.allclose(ref['first'],out['first'],atol=1e-9,rtol=1e-5) and np.allclose(ref['second'],out['second'],atol=1e-10,rtol=1e-5) and np.allclose(rq,q,atol=1e-5,rtol=1e-4);torch.cuda.synchronize()
 return g,q,out,elapsed,time.perf_counter()-check_start

@torch.no_grad()
def main():
 freeze();dump(R/'CPU_AUDIT.json',cpu_preflight());setup(0);start=time.perf_counter();data=datasets();ev={b:Evaluator(b) for b in [256,8192]};pool=torch.cuda.graph_pool_handle();eng={l:MomentVectorEngine(l,batch=8192,radius=.01,moment='rms',activation='relu',pool=pool) for l in LAYERS};labels={n:d[1].cpu().numpy() for n,d in zip(['train','validation'],data[:2])};(R/'evaluations').mkdir();(R/'units').mkdir();cache=set();units=[];parents=[];evaluation_seconds=0.;x,y=data[0]
 for n,yy in labels.items():np.save(R/f'{n}_labels.npy',yy)
 dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),preparation_seconds=time.perf_counter()-start))
 def evaluate(c,s,split):
  nonlocal evaluation_seconds
  ident=key(c,s);ck=(ident,split)
  if ck not in cache:
   if time.perf_counter()-start>2300:raise TimeoutError('Predeclared limit')
   t=time.perf_counter();arrays={}
   for b,evaluator in ev.items():
    ls,pr=evaluator.full(c,s,*data[0 if split=='train' else 1]);arrays[f'loss_{b}']=ls;arrays[f'pred_{b}']=pr
   np.savez_compressed(R/'evaluations'/f'{ident}-{split}.npz',codes=c.cpu().numpy(),scales=s.cpu().numpy(),**arrays);cache.add(ck);evaluation_seconds+=time.perf_counter()-t
  return ident
 def arrays(ident,split):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a:return {str(b):(a[f'loss_{b}'].copy(),a[f'pred_{b}'].copy()) for b in ev}
 def diffs(base,ident,split):
  a=arrays(ident,split);return {b:delta(base[b],a[b],labels[split]) for b in base}
 for seed in range(3):
  for stage in STAGES:
   cp=torch.load(R/'inputs'/f's{seed}-{stage}.pt',map_location='cpu',weights_only=False);c,s=cp['codes'].cuda(),cp['scales'].cuda();original=c.clone();fixed=s.clone();parent=evaluate(c,s,'train');evaluate(c,s,'validation');bt=arrays(parent,'train');bv=arrays(parent,'validation');pv=stats(*bv['256'],labels['validation']);assert pv['accuracy']==cp['validation']['accuracy'] and abs(pv['loss']-cp['validation']['loss'])<1e-6;parents.append(dict(seed=seed,stage=stage,key=parent,seconds=cp['seconds'],validation=pv));dump(R/'parents.json',parents)
   for layer in LAYERS:
    begin=time.perf_counter();out=R/'units'/f's{seed}-{stage}-l{layer:02d}';out.mkdir();lo,hi=OFF[layer:layer+2];base=c[lo:hi].cpu().numpy();pi,ris=batch_ids(seed,stage,layer);np.savez_compressed(out/'batches.npz',P=pi,R=ris);state=state_of(cp,layer);g,q,common,seconds,audit_seconds=measure(eng[layer],c,s,x[pi],y[pi],state);anchors=order_edges(base,q)[:6];assert anchors==reference_edges(base,q)[:6];saved=dict(g_P=g,q_P=q,m_P=common['first'],v_P=common['second'],t_P=np.array(common['t']));records=[];states={parent:c};seen={m:set() for m in MODES};times={m:seconds for m in MODES};raw_pairs=[]
    for slot,a in enumerate(anchors):
     ca=c.clone();ca[int(lo)+a[0]]+=a[1];after_a=ca[lo:hi].cpu().numpy();mode_order=MODES if (len(units)+slot)%2==0 else list(reversed(MODES));measurements={}
     for mode in mode_order:
      cc=c if mode=='original_rerun' else ca;g2,q2,st,secs,checks=measure(eng[layer],cc,s,x[ris[slot]],y[ris[slot]],common);times[mode]+=secs;audit_seconds+=checks;prefix=f'{mode}_{slot}';saved.update({prefix+'_g':g2,prefix+'_q':q2,prefix+'_m':st['first'],prefix+'_v':st['second'],prefix+'_t':np.array(st['t'])});t=time.perf_counter();b,rank=choose(after_a,q2,a,seen[mode]);assert (b,rank)==reference_choose(after_a,q2,a,seen[mode]);seen[mode].add(signature(a,b));times[mode]+=time.perf_counter()-t;keys={};results={}
      for name,edges in [('A',[a]),('B',[b]),('AB',[a,b])]:
       target=c.clone()
       for i,d in edges:target[int(lo)+i]+=d
       assert int((target!=c).sum())==len(edges) and bool((target.abs()<=1).all());ident=evaluate(target,s,'train');states[ident]=target;keys[name]=ident;results[name]=diffs(bt,ident,'train')
      inter=interaction(results['A'],results['B'],results['AB']);record=dict(mode=mode,slot=slot,A=list(a),B=list(b),partner_rank=rank,keys=keys,train=results,interaction=inter,robust_synergy=all(v['synergy'] for v in inter.values()));records.append(record);measurements[mode]=(g2,q2,record)
     gg,qq,cr=measurements['original_rerun'];gc_,qc_,rr=measurements['conditional'];rel=lambda a,b:float(np.linalg.norm(a.astype(float)-b.astype(float))/max(np.linalg.norm(a.astype(float)),1e-30));raw_pairs.append(dict(slot=slot,partner_changed=cr['B']!=rr['B'],gradient_relative_change=rel(gg,gc_),score_relative_change=rel(qq,qc_)))
    assert all(len(v)==6 for v in seen.values());records.sort(key=lambda a:(MODES.index(a['mode']),a['slot']));np.savez_compressed(out/'measurements.npz',**saved);zero={b:delta(bt[b],bt[b],labels['train']) for b in bt};picks={}
    for mode in MODES:
     candidates=[(parent,zero)]+[(r['keys']['AB'],r['train']['AB']) for r in records if r['mode']==mode];ident,tr=max(candidates,key=lambda z:z[1]['256']['correct_gain']);evaluate(states[ident],s,'validation');picks[mode]=dict(key=ident,train=tr,validation=diffs(bv,ident,'validation'))
    unit=dict(seed=seed,stage=stage,layer=layer,parent=parent,anchors=[list(a) for a in anchors],pairs=records,picks=picks,conditional_effects=raw_pairs,proposal_seconds=times,measurement_audit_seconds=audit_seconds,seconds=time.perf_counter()-begin);dump(out/'result.json',unit);units.append(unit);assert torch.equal(c,original) and torch.equal(s,fixed);dump(R/'RUNNING.json',dict(status='diagnosing',pid=os.getpid(),completed_units=len(units),planned_units=48,seed=seed,stage=stage,layer=layer,seconds=time.perf_counter()-start));print('E150',len(units),'/48',seed,stage,layer,round(time.perf_counter()-start,1),flush=True);del states;gc.collect()
 summary=summarize(units);summary.update(status='complete',units=48,pair_slots=576,unique_evaluations=len(cache),evaluation_seconds=evaluation_seconds,seconds=time.perf_counter()-start,weight_updates=0,test_evaluations=0);dump(R/'summary.json',summary);audit(units);report(summary);archive()

def summarize(units):
 rows=[];stage_differences=[]
 for stage in STAGES:
  us=[u for u in units if u['stage']==stage]
  for mode in MODES:
   ps=[p for u in us for p in u['pairs'] if p['mode']==mode];r=dict(stage=stage,mode=mode,units=len(us),pairs=len(ps),robust_synergy=sum(p['robust_synergy'] for p in ps),robust_improving=sum(all(p['train']['AB'][b]['correct_gain']>0 for b in ['256','8192']) for p in ps),proposal_seconds=sum(u['proposal_seconds'][mode] for u in us))
   for split in ['train','validation']:
    for shape in ['256','8192']:r[f'{split}_{shape}_gain']=sum(u['picks'][mode][split][shape]['correct_gain'] for u in us)
   rows.append(r)
  d=dict(stage=stage,units=len(us),partner_changes=sum(p['partner_changed'] for u in us for p in u['conditional_effects']),paired_candidates=6*len(us))
  for split in ['train','validation']:
   for shape in ['256','8192']:d[f'{split}_{shape}_difference']=sum(u['picks']['conditional'][split][shape]['correct_gain']-u['picks']['original_rerun'][split][shape]['correct_gain'] for u in us)
  d['mean_gradient_relative_change']=float(np.mean([p['gradient_relative_change'] for u in us for p in u['conditional_effects']])) if us else None;d['mean_score_relative_change']=float(np.mean([p['score_relative_change'] for u in us for p in u['conditional_effects']])) if us else None;stage_differences.append(d)
 by_seed=[]
 for seed in range(3):
  us=[u for u in units if u['seed']==seed and u['stage']!='initial'];by_seed.append(dict(seed=seed,units=len(us),train_primary_difference=sum(u['picks']['conditional']['train']['256']['correct_gain']-u['picks']['original_rerun']['train']['256']['correct_gain'] for u in us)))
 ds=[d for d in stage_differences if d['stage']!='initial'];nonnegative=all(d['train_256_difference']>=0 and d['train_8192_difference']>=0 for d in ds);positive=sum(d['train_256_difference']>0 and d['train_8192_difference']>0 for d in ds)>=2;seed_consistency=all(d['train_primary_difference']>=0 for d in by_seed);gate=dict(all_trained_stages_nonnegative=nonnegative,two_stages_positive=positive,all_seeds_nonnegative=seed_consistency,passed=bool(nonnegative and positive and seed_consistency))
 return dict(rows=rows,stage_differences=stage_differences,trained_by_seed=by_seed,mechanism_gate=gate,learning_candidate='conditional' if gate['passed'] else None,validation_used_for_gate=False)

def audit(units):
 dump(R/'RUNNING.json',dict(status='audit',units=len(units)));labels={s:np.load(R/f'{s}_labels.npy') for s in ['train','validation']};checked=0
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h and sha(HERE/n)==h
 for n,a in read(R/'input_hashes.json').items():assert sha(R/'inputs'/n)==a['sha256'] and sha(Path(a['path']))==a['sha256']
 def verify(cp,c,parent,ident,split,expected):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a,np.load(R/'evaluations'/f'{parent}-{split}.npz') as b:
   assert np.array_equal(c,a['codes']) and np.array_equal(cp['scales'].numpy(),a['scales']) and key(torch.from_numpy(a['codes']),torch.from_numpy(a['scales']))==ident
   for shape in ['256','8192']:assert delta((b[f'loss_{shape}'],b[f'pred_{shape}']),(a[f'loss_{shape}'],a[f'pred_{shape}']),labels[split])==expected[shape]
 for u in units:
  seed,stage,layer=u['seed'],u['stage'],u['layer'];cp=torch.load(R/'inputs'/f's{seed}-{stage}.pt',map_location='cpu',weights_only=False);base=cp['codes'].numpy();lo,hi=OFF[layer:layer+2];out=R/'units'/f's{seed}-{stage}-l{layer:02d}';states={u['parent']:base};pi,ris=batch_ids(seed,stage,layer)
  with np.load(out/'batches.npz') as a:assert np.array_equal(a['P'],pi) and np.array_equal(a['R'],ris)
  with np.load(out/'measurements.npz') as a:
   def check(prefix,st):
    ref,q=cpu_moment(st,a['g_P'] if prefix=='P' else a[prefix+'_g']);m=a['m_P'] if prefix=='P' else a[prefix+'_m'];v=a['v_P'] if prefix=='P' else a[prefix+'_v'];t=int(a['t_P'] if prefix=='P' else a[prefix+'_t']);qq=a['q_P'] if prefix=='P' else a[prefix+'_q'];assert ref['t']==t and np.allclose(ref['first'],m,atol=1e-9,rtol=1e-5) and np.allclose(ref['second'],v,atol=1e-10,rtol=1e-5) and np.allclose(q,qq,atol=1e-5,rtol=1e-4);return dict(first=m.copy(),second=v.copy(),t=t)
   common=check('P',state_of(cp,layer));anchors=reference_edges(base[lo:hi],a['q_P'])[:6];assert [list(x) for x in anchors]==u['anchors'];seen={m:set() for m in MODES}
   for p in u['pairs']:
    mode,slot=p['mode'],p['slot'];prefix=f'{mode}_{slot}';check(prefix,common);aa=tuple(p['A']);assert aa==anchors[slot];after=base[lo:hi].copy();after[aa[0]]+=aa[1];bb,rank=reference_choose(after,a[prefix+'_q'],aa,seen[mode]);assert list(bb)==p['B'] and rank==p['partner_rank'];seen[mode].add(signature(aa,bb))
    for name,edges in [('A',[aa]),('B',[bb]),('AB',[aa,bb])]:
     c=base.copy()
     for i,d in edges:c[lo+i]+=d
     assert np.count_nonzero(c!=base)==len(edges) and np.max(np.abs(c.astype(int)-base.astype(int)))==1 and np.max(np.abs(c))<=1;verify(cp,c,u['parent'],p['keys'][name],'train',p['train'][name]);states[p['keys'][name]]=c;checked+=1
    ii=interaction(p['train']['A'],p['train']['B'],p['train']['AB']);assert ii==p['interaction'] and all(v['synergy'] for v in ii.values())==p['robust_synergy']
   assert all(len(x)==6 for x in seen.values())
   for d in u['conditional_effects']:
    slot=d['slot'];pp=[p for p in u['pairs'] if p['slot']==slot];assert pp[0]['A']==pp[1]['A'] and (pp[0]['B']!=pp[1]['B'])==d['partner_changed']
    for field,suffix in [('gradient','g'),('score','q')]:
     x=a[f'original_rerun_{slot}_{suffix}'].astype(float);y=a[f'conditional_{slot}_{suffix}'].astype(float);val=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30));assert val==d[f'{field}_relative_change']
  for mode,pick in u['picks'].items():
   choices=[(u['parent'],0)]+[(p['keys']['AB'],p['train']['AB']['256']['correct_gain']) for p in u['pairs'] if p['mode']==mode];assert pick['key']==max(choices,key=lambda x:x[1])[0]
   for split in ['train','validation']:verify(cp,states[pick['key']],u['parent'],pick['key'],split,pick[split])
  print('E150 AUDIT',seed,stage,layer,flush=True)
 assert len(units)==48 and checked==1728;stored=read(R/'summary.json');assert all(stored[k]==v for k,v in summarize(units).items());dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,units=48,pairs=576,single_joint_records=checked,all_cpu_moments_verified=True,all_cpu_candidates_verified=True,all_batches_regenerated=True,all_codes_and_reductions_verified=True,train_only_selection_verified=True,source_input_hashes_verified=True,branch_graph_eager_and_statistics_restore=True,original_parent_unchanged=True))

def report(s):
 lines=['# E150：仮変更後の感度による条件付き2座標候補生成','','3系列×未学習/30秒/900秒/3600秒×層0/3/8/15の48状態。各方式6固有候補、各2座標変更。元状態で再測定するoriginal_rerunに対し、第1変更Aを仮適用して再測定するconditionalを比較。1回目測定共通、2回目はAごとの独立R、方式間は同じR。共通の1回目後EMAから分岐し、他の候補の統計を混ぜない。','','|段階|Bが変わった候補|選択候補のtrain正解差 対照比 主/別|選択候補の検証正解差 対照比 主/別|','|---|---:|---|---|']
 for d in s['stage_differences']:lines.append(f"|{d['stage']}|{d['partner_changes']}/{d['paired_candidates']}|{d['train_256_difference']:+d}/{d['train_8192_difference']:+d}|{d['validation_256_difference']:+d}/{d['validation_8192_difference']:+d}|")
 lines+=['','各段階12状態の独立仮変更の合計で、連続学習の終端精度ではない。train全件を使う楽観的選択。検証は選択後のみ測定、方式の選択基準に使わない。主/別は推論chunk256/8192。','','|段階|方式|単独非改善・同時改善 両形状|同時改善 両形状|感度測定/候補構築秒|選択のtrain正解差 主/別|選択の検証正解差 主/別|','|---|---|---:|---:|---:|---|---|']
 for r in s['rows']:lines.append(f"|{r['stage']}|{r['mode']}|{r['robust_synergy']}|{r['robust_improving']}|{r['proposal_seconds']:.2f}|{r['train_256_gain']:+d}/{r['train_8192_gain']:+d}|{r['validation_256_gain']:+d}/{r['validation_8192_gain']:+d}|")
 lines+=['','各行72ペア。両形状で単独A/Bが非改善、ABが改善を相互作用改善とする。精度閾値の非加法性と内部ネットワークの相互作用の原因分離はしていない。','','|段階|raw感度の相対変化平均|RMS scoreの相対変化平均|','|---|---:|---:|']
 for d in s['stage_differences']:lines.append(f"|{d['stage']}|{d['mean_gradient_relative_change']:.6f}|{d['mean_score_relative_change']:.6f}|")
 lines+=['','相対変化は対照との差のL2 norm / 対照L2 norm（下限1e-30）。初期状態の第1測定前EMAはゼロで、それ以外は元履歴を引き継ぐ。全段階を同じB8192/radius.01で測り、元学習時のbatch/半径を再現していない。','','## 事前の機構確認基準','',str(s['mechanism_gate']),'',f"短期学習比較候補：{s['learning_candidate']}。未学習段階は基準から除外。親別の学習済み3段階のtrain主形状差：{s['trained_by_seed']}。",'', '基準は学習済み3段階で主/別形状とも非負、うち2段階で双方とも正、各親の主形状集計が非負。最終採用の基準ではない。']
 if not s['learning_candidate']:lines+=['','基準未達につき短期学習へ自動移行しない。候補が変わることやCEが改善することだけを学習則の精度向上としない。']
 lines+=['',f"固有モデル×split評価{s['unique_evaluations']}、推論/保存{s['evaluation_seconds']:.1f}秒、事後監査/包装前{s['seconds']:.1f}秒。1方式7回相当の感度測定で、共通Pは両者へ同じ費用を割当。分岐監査のeager追加計算は別記、追加評価を無料扱いした学習速度の主張はしない。",'', '全分岐のgraph/eager・CPU EMA/t・独立候補順位・同じR再生成・6固有候補・2座標隣接合法性・親/scale不変・全例別再集計・trainのみ選択・hash・ZIPを監査。backprop/STE/潜在連続重み/画像変換/test/diagnostic分割/実学習なし。']
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E150_条件付き2座標候補生成.md').write_text(body)

def archive():
 s=read(R/'summary.json');dump(R/'FINAL_STATUS.json',dict(status='complete',units=48,pairs=576,learning_candidate=s['learning_candidate'],weight_updates=0,test_evaluations=0));dump(R/'RUNNING.json',dict(status='complete',units=48));report=HERE.parent/'doc/TDT-v6.0_E150_条件付き2座標候補生成.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E150_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E150 COMPLETE, archive verified',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
