"""Frozen accuracy-based candidate coverage diagnostic; no optimization or test use."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,initial,setup,datasets,dump
from moment_vector_engine import MomentVectorEngine
from activation_evaluator import ActivationEvaluator
from diagnose_v60_e127 import Evaluator,stats,key
from forward_coordinate_engine_v2 import KS
R=HERE/'results/e134-v60-20260925'
FAMILIES=['baseline','single_rank','rank_window','raw','resampled','random']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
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
 shutil.copy2(HERE/'E134_CANDIDATE_COVERAGE_PROTOCOL.md',src)
 refs={}
 for seed in [0,1,2]:
  old=HERE/('results/e132-v60-20260924' if seed==0 else 'results/e133-v60-20260924');assert read(old/'FINAL_STATUS.json')['status']=='complete' and read(old/'INTEGRITY_AUDIT.json')['passed']
  p=old/'runs'/('moment_control' if seed==0 else f's{seed}/moment_control')/'last.pt';assert sha(p)==read(old/'archive_manifest.json')[str(p.relative_to(HERE.parent))]
  dest=inp/f's{seed}.pt';shutil.copy2(p,dest);refs[f's{seed}']=dict(path=str(p),copy=dest.name,sha256=sha(p))
 for n in ['moment_vector_engine.py','forward_coordinate_engine_v2.py','activation_evaluator.py','experiment_v59.py']:
  assert sha(HERE/n)==read(HERE/'results/e132-v60-20260924/source_hashes.json')[n]
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
 dump(R/'PREFLIGHT_REFERENCE.json',dict(passed=True,e132_kernel_hashes_identical=True,full_stage_numerical_audit_reused=True))

def ranked(base,score,offset=0,singles=False):
 costs=torch.stack([torch.where(base>-1,-score,torch.inf),torch.where(base<1,score,torch.inf)],1);v,edge=costs.min(1);order=torch.argsort(v,stable=True);ix=order[offset:offset+32];delta=(2*edge[ix]-1)*(v[ix]<0);out=[]
 for j,k in enumerate(KS[1:]):
  z=base.clone();chosen=ix[j:j+1] if singles else ix[:k];ds=delta[j:j+1] if singles else delta[:k];z[chosen]=(z[chosen].long()+ds).to(torch.int8);out.append(z)
 # Independent CPU lexicographic enumeration of legal costs and tie order.
 b=base.cpu().numpy();q=score.cpu().numpy();left=np.where(b>-1,-q,np.inf);right=np.where(b<1,q,np.inf);directions=np.where(left<=right,-1,1);values=np.minimum(left,right);idx=np.argsort(values,kind='stable')[offset:offset+32]
 for j,k in enumerate(KS[1:]):
  z=b.copy();chosen=idx[j:j+1] if singles else idx[:k];z[chosen]+=np.where(values[chosen]<0,directions[chosen],0).astype(np.int8);assert np.array_equal(z,out[j].cpu().numpy())
 return out

def delta(a,b,labels):
 la,pa=a;lb,pb=b;before=pa==labels;after=pb==labels;corrected=int((~before&after).sum());broken=int((before&~after).sum());gain=int(after.sum()-before.sum());assert gain==corrected-broken
 return dict(correct_gain=gain,accuracy_pp=100*gain/len(labels),ce_delta=float((lb.astype(float)-la.astype(float)).mean()),corrected=corrected,broken=broken)

def summarize(units):
 result=[]
 for seed in [0,1,2]:
  us=[u for u in units if u['seed']==seed];counts=dict(baseline_has_improvement=0,outside_only=0,none_found=0,ce_rule_misses_available=0)
  families={f:dict(slots=0,nonstay=0,improving=0,robust_improving=0,ce_worse_but_accuracy_improved=0) for f in FAMILIES}
  rules={k:dict(train_gain_sum=0,validation_gain_sum=0,validation_alternate_gain_sum=0,validation_improving_units=0) for k in ['ce_sg','accuracy_sg','baseline_oracle','expanded_oracle']}
  for u in us:
   base=[r for r in u['candidates'] if r['family']=='baseline'];others=[r for r in u['candidates'] if r['family']!='baseline'];has=lambda rows:any(r['train']['256']['correct_gain']>0 and r['train']['8192']['correct_gain']>0 for r in rows)
   b,o=has(base),has(others);counts['baseline_has_improvement' if b else 'outside_only' if o else 'none_found']+=1
   chosen=u['rules']['ce_sg'];counts['ce_rule_misses_available']+=int(b and not(chosen['train']['256']['correct_gain']>0 and chosen['train']['8192']['correct_gain']>0))
   for r in u['candidates']:
    f=families[r['family']];f['slots']+=1;f['nonstay']+=int(r['changes']>0);f['improving']+=int(r['train']['256']['correct_gain']>0);f['robust_improving']+=int(r['train']['256']['correct_gain']>0 and r['train']['8192']['correct_gain']>0);f['ce_worse_but_accuracy_improved']+=int(r['train']['256']['correct_gain']>0 and r['train']['256']['ce_delta']>1e-7)
   for k,r in u['rules'].items():
    rr=rules[k];rr['train_gain_sum']+=r['train']['256']['correct_gain'];rr['validation_gain_sum']+=r['validation']['256']['correct_gain'];rr['validation_alternate_gain_sum']+=r['validation']['8192']['correct_gain'];rr['validation_improving_units']+=int(r['validation']['256']['correct_gain']>0)
  result.append(dict(seed=seed,units=len(us),categories=counts,families=families,rules=rules))
 return result

@torch.no_grad()
def main():
 freeze();setup(0);start=time.perf_counter();data=datasets();timer=time.perf_counter();labels={n:d[1].cpu().numpy() for n,d in zip(['train','validation'],data[:2])};ev={256:Evaluator(256),8192:Evaluator(8192)};sel=ActivationEvaluator(7,8192,activation='relu');guard=ActivationEvaluator(2,8192,activation='relu');(R/'evaluations').mkdir();(R/'units').mkdir()
 for split,y in labels.items():np.save(R/f'{split}_labels.npy',y)
 dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_seconds=timer-start))
 cache={};units=[];parents=[]
 def evaluate(c,s,split):
  ident=key(c,s);ck=(ident,split)
  if ck not in cache:
   if time.perf_counter()-timer>1800:raise TimeoutError('Predeclared 1800-second limit')
   arrays={};summ={};dataset=data[0 if split=='train' else 1]
   for chunk in [256,8192]:
    ls,pr=ev[chunk].full(c,s,*dataset);arrays[f'loss_{chunk}']=ls;arrays[f'pred_{chunk}']=pr;summ[str(chunk)]=stats(ls,pr,labels[split])
   np.savez_compressed(R/'evaluations'/f'{ident}-{split}.npz',codes=c.cpu().numpy(),scales=s.cpu().numpy(),**arrays);cache[ck]=summ
  return ident,cache[ck]
 def arrays(ident,split):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a:return {str(b):(a[f'loss_{b}'].copy(),a[f'pred_{b}'].copy()) for b in [256,8192]}
 def differences(base,ident,split):
  a=arrays(ident,split);return {b:delta(base[b],a[b],labels[split]) for b in ['256','8192']}
 for seed in [0,1,2]:
  cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);c,s=cp['codes'].cuda(),cp['scales'].cuda();assert torch.equal(s.cpu(),initial(seed)[1]);assert len(cp['evidence'])==16
  parent,trainstats=evaluate(c,s,'train');_,valstats=evaluate(c,s,'validation');assert valstats['256']['accuracy']==cp['validation']['accuracy'] and abs(valstats['256']['loss']-cp['validation']['loss'])<1e-6
  base_train=arrays(parent,'train');base_val=arrays(parent,'validation');parents.append(dict(seed=seed,key=parent,train=trainstats,validation=valstats));dump(R/'parents.json',parents)
  for layer in range(16):
   begin=time.perf_counter();out=R/'units'/f's{seed}-l{layer:02d}';out.mkdir();rng=np.random.default_rng(1340000+100*seed+layer);pi,si,gi,qi=rng.choice(len(data[0][0]),4*8192,replace=False).reshape(4,8192);np.savez_compressed(out/'batches.npz',P=pi,S=si,G=gi,Q=qi)
   x,y=data[0];base=c[OFF[layer]:OFF[layer+1]];eng=MomentVectorEngine(layer,batch=8192,radius=.01,moment='rms',activation='relu');saved=cp['evidence'][layer]
   def restore():
    eng.first.copy_(saved['first']);eng.second.copy_(saved['second']);eng.t=saved['t'];assert torch.equal(eng.first.cpu(),saved['first']) and torch.equal(eng.second.cpu(),saved['second']) and eng.t==saved['t']
   restore();eng.load(c,s,x[pi],y[pi],rng);eng.graph.replay();g=eng.gradient.clone();o=eng.output.clone();eo,eg=eng.run();assert torch.equal(g,eg) and torch.equal(o,eo);del eo,eg,o
   actual=eng.propose(c,s,x[pi],y[pi],rng).clone();assert torch.equal(g,eng.gradient);score=eng.first/(1-.9**eng.t)/((eng.second/(1-.99**eng.t)).sqrt()+1e-8)
   groups={'baseline':ranked(base,score),'single_rank':ranked(base,score,offset=1,singles=True),'rank_window':ranked(base,score,offset=32),'raw':ranked(base,g)};assert torch.equal(torch.stack([base]+groups['baseline']),actual)
   restore();alternate=eng.propose(c,s,x[qi],y[qi],rng).clone();scoreq=eng.first/(1-.9**eng.t)/((eng.second/(1-.99**eng.t)).sqrt()+1e-8);groups['resampled']=ranked(base,scoreq);assert torch.equal(torch.stack([base]+groups['resampled']),alternate)
   rr=np.random.default_rng(1349000+100*seed+layer);ix=rr.permutation(len(base))[:32];bn=base.cpu().numpy();d=np.where(bn[ix]!=0,-bn[ix],rr.choice([-1,1],32)).astype(np.int8);groups['random']=[]
   for k in KS[1:]:
    z=base.clone();ii=torch.as_tensor(ix[:k],device='cuda');z[ii]+=torch.as_tensor(d[:k],device='cuda');groups['random'].append(z)
   np.savez_compressed(out/'proposal.npz',gradient_p=g.cpu().numpy(),gradient_q=eng.gradient.cpu().numpy(),score_p=score.cpu().numpy(),score_q=scoreq.cpu().numpy(),**{f:torch.stack(z).cpu().numpy() for f,z in groups.items()})
   del eng,g,score,scoreq,alternate;gc.collect();torch.cuda.empty_cache()
   keys=[];rows=[];codes_by_key={parent:c};sg_arrays={};s_errors=[];g_errors=[]
   for j,z in enumerate(actual):
    cc=c.clone();cc[OFF[layer]:OFF[layer+1]]=z
    for name,ids,errors in [('S',si,s_errors),('G',gi,g_errors)]:
     ls,pr=ev[8192].full(cc,s,x[ids],y[ids]);sg_arrays[f'{name}_loss_{j}']=ls;sg_arrays[f'{name}_pred_{j}']=pr;errors.append(int((pr!=labels['train'][ids]).sum()))
   np.savez_compressed(out/'sg.npz',**sg_arrays)
   sl=sel.losses(c,s,np.arange(OFF[layer],OFF[layer+1]),actual.cpu().numpy(),x,y,np.tile(si,(7,1)));assert max(abs(float(sl[j])-float(sg_arrays[f'S_loss_{j}'].astype(float).mean())) for j in range(7))<1e-6
   jc=int(np.argmin(sl));gl=guard.losses(c,s,np.arange(OFF[layer],OFF[layer+1]),torch.stack([base,actual[jc]]).cpu().numpy(),x,y,np.tile(gi,(2,1)));assert abs(float(gl[1])-float(sg_arrays[f'G_loss_{jc}'].astype(float).mean()))<1e-6
   ce_pick=jc if gl[1]<gl[0] else 0;ja=int(np.argmin(s_errors));acc_pick=ja if g_errors[ja]<g_errors[0] else 0
   for family in FAMILIES:
    for j,z in enumerate(groups[family]):
     cc=c.clone();cc[OFF[layer]:OFF[layer+1]]=z;changed=torch.nonzero(cc!=c).flatten();assert len(changed)<=KS[j+1] if family!='single_rank' else len(changed)<=1
     assert bool((cc.abs()<=1).all()) and bool(((cc-c).abs()<=1).all());ident,_=evaluate(cc,s,'train');codes_by_key[ident]=cc;keys.append(ident)
     rows.append(dict(family=family,slot=j,k=1 if family=='single_rank' else KS[j+1],key=ident,changes=len(changed),indices=changed.cpu().tolist(),values=cc[changed].cpu().tolist(),train=differences(base_train,ident,'train')))
   base_rows=rows[:6];normal=[parent]+[r['key'] for r in base_rows];all_keys=[parent]+keys
   # Accuracy-only tie-breaking preserves stay, then fixed family/slot order.
   gain={parent:0,**{r['key']:r['train']['256']['correct_gain'] for r in rows}}
   picks=dict(ce_sg=normal[ce_pick],accuracy_sg=normal[acc_pick],baseline_oracle=max(normal,key=lambda k:gain[k]),expanded_oracle=max(all_keys,key=lambda k:gain[k]));rules={}
   for name,ident in picks.items():
    evaluate(codes_by_key[ident],s,'validation');rules[name]=dict(key=ident,train=differences(base_train,ident,'train'),validation=differences(base_val,ident,'validation'))
   unit=dict(seed=seed,layer=layer,parent_key=parent,selection_losses=sl.tolist(),guard_losses=gl.tolist(),s_errors=s_errors,g_errors=g_errors,ce_selected=jc,ce_accepted=ce_pick,accuracy_selected=ja,accuracy_accepted=acc_pick,candidates=rows,rules=rules,unique_candidates=len(set(keys)-{parent}),seconds=time.perf_counter()-begin)
   dump(out/'result.json',unit);units.append(unit);dump(R/'RUNNING.json',dict(status='diagnosing',pid=os.getpid(),completed_units=len(units),planned_units=48,seed=seed,layer=layer,seconds=time.perf_counter()-timer));print('E134',len(units),'/48',seed,layer,round(time.perf_counter()-timer,1),flush=True)
   del codes_by_key,actual,groups;gc.collect()
 dump(R/'summary.json',dict(status='complete',seeds=summarize(units),units=48,candidate_slots=len(units)*36,unique_evaluations=len(cache),seconds=time.perf_counter()-timer,test_evaluations=0,weight_updates=0))
 audit(units,parents);report();archive()

def audit(units,parents):
 labels={s:np.load(R/f'{s}_labels.npy') for s in ['train','validation']};parent={p['seed']:p['key'] for p in parents}
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for v in read(R/'input_hashes.json').values():assert sha(R/'inputs'/v['copy'])==v['sha256'] and sha(Path(v['path']))==v['sha256']
 for u in units:
  seed=u['seed'];cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);base=cp['codes'].numpy();out=R/'units'/f"s{seed}-l{u['layer']:02d}"
  for r in u['candidates']:
   with np.load(R/'evaluations'/f"{r['key']}-train.npz") as a,np.load(R/'evaluations'/f"{parent[seed]}-train.npz") as b:
    rebuilt=base.copy();rebuilt[r['indices']]=r['values'];assert np.array_equal(rebuilt,a['codes']);assert np.array_equal(cp['scales'].numpy(),a['scales']);assert key(torch.from_numpy(a['codes']),torch.from_numpy(a['scales']))==r['key']
    for chunk in [256,8192]:
     got=delta((b[f'loss_{chunk}'],b[f'pred_{chunk}']),(a[f'loss_{chunk}'],a[f'pred_{chunk}']),labels['train']);assert got==r['train'][str(chunk)]
  with np.load(out/'sg.npz') as a,np.load(out/'batches.npz') as ids:
   for name,keyname in [('S','s_errors'),('G','g_errors')]:assert [int((a[f'{name}_pred_{j}']!=labels['train'][ids[name]]).sum()) for j in range(7)]==u[keyname]
  normal=[parent[seed]]+[r['key'] for r in u['candidates'][:6]];all_keys=[parent[seed]]+[r['key'] for r in u['candidates']];gain={parent[seed]:0,**{r['key']:r['train']['256']['correct_gain'] for r in u['candidates']}}
  jc=int(np.argmin(u['selection_losses']));ja=int(np.argmin(u['s_errors']));expected=dict(ce_sg=normal[jc if u['guard_losses'][1]<u['guard_losses'][0] else 0],accuracy_sg=normal[ja if u['g_errors'][ja]<u['g_errors'][0] else 0],baseline_oracle=max(normal,key=lambda k:gain[k]),expanded_oracle=max(all_keys,key=lambda k:gain[k]))
  for name,r in u['rules'].items():
   assert r['key']==expected[name]
   for split in ['train','validation']:
    with np.load(R/'evaluations'/f"{r['key']}-{split}.npz") as a,np.load(R/'evaluations'/f"{parent[seed]}-{split}.npz") as b:
     for chunk in [256,8192]:assert delta((b[f'loss_{chunk}'],b[f'pred_{chunk}']),(a[f'loss_{chunk}'],a[f'pred_{chunk}']),labels[split])==r[split][str(chunk)]
 assert len(units)==48 and sum(len(u['candidates']) for u in units)==1728
 dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,units=48,candidate_slots=1728,source_input_hashes=True,full_saved_prediction_reduction=True,candidate_codes_reconstructed=True,accuracy_rule_choices_verified=True,all_first_chunks_graph_eager_exact=True,all_proposal_gradient_graph_eager_exact=True,cpu_rank_enumeration_verified=True,checkpoint_statistics_restored=True,parent_validation_verified=True))

def report():
 summary=read(R/'summary.json');lines=['# E134：精度改善候補の存在・候補集合・採否','','感度方式の1時間終端モデルseed0/1/2を固定、各16層の反実仮想。精度が主指標、CE悪化は候補の拒否理由にしない。学習・testなし。','','|seed|通常候補に改善あり|拡張候補だけに改善あり|両方未発見|通常に改善ありだがCE-S/Gでは改善せず|','|---:|---:|---:|---:|---:|']
 for s in summary['seeds']:
  c=s['categories'];lines.append(f"|{s['seed']}|{c['baseline_has_improvement']}|{c['outside_only']}|{c['none_found']}|{c['ce_rule_misses_available']}|")
 lines+=['','改善は全train正解数がchunk256と8192の両方で増えること。各seed16単位。未発見は有限の候補集合の範囲内。通常候補は6、拡張は追加30候補なので探索費用は不均等。','','## 候補family別（主形状/両形状での改善件数）','','|seed|family|候補枠|非stay|精度改善|両形状改善|精度改善・CE悪化|','|---:|---|---:|---:|---:|---:|---:|']
 for s in summary['seeds']:
  for f,v in s['families'].items():lines.append(f"|{s['seed']}|{f}|{v['slots']}|{v['nonstay']}|{v['improving']}|{v['robust_improving']}|{v['ce_worse_but_accuracy_improved']}|")
 lines+=['','候補枠は重複を含む。単独familyは6候補ずつで共通stayを含む。baseline=通常入れ子、single_rank=順位2〜7の単独、rank_window=順位33〜64の入れ子、raw=現在感度、resampled=別P、random=合法ランダム入れ子。','','## trainだけで選んだ更新のvalidation移行','','|seed|規則|train正解数差平均|validation正解数差平均|validation別形状の差平均|validation改善単位|','|---:|---|---:|---:|---:|---:|']
 for s in summary['seeds']:
  for k,v in s['rules'].items():lines.append(f"|{s['seed']}|{k}|{v['train_gain_sum']/16:+.3f}|{v['validation_gain_sum']/16:+.3f}|{v['validation_alternate_gain_sum']/16:+.3f}|{v['validation_improving_units']}/16|")
 lines+=['','各単位は同じ親からの独立した仮想変更であり、平均/合計は連続学習後の精度差ではない。oracleは全train情報から選ぶ楽観的診断上限で、実用的選択器や手法採択の根拠ではない。validationから候補を選び直していない。利用済みvalidationであり未知testへの改善は主張しない。','','学習の採用判断は別途、同時間予算・固定終端精度・複数seedで行う。今回の結果だけでは採用しない。','','全1728候補の合法性・保存コード再構成・例別精度/CE/正誤遷移・選択規則・親validation・入力/ソースhashを監査。統計は実履歴を復元しresetなし。既存全段階数値監査は同一hashを確認して参照し、新たな全段階測定とは呼ばない。',f"\n所要時間（最終監査・包装前）{summary['seconds']:.1f}秒。一次データtdt_mnist/results/e134-v60-20260925/。"]
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E134_精度改善候補の存在と候補集合.md').write_text(body)

def archive():
 dump(R/'FINAL_STATUS.json',dict(status='complete',units=48,candidate_slots=1728,weight_updates=0,test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete',units=48))
 report=HERE.parent/'doc/TDT-v6.0_E134_精度改善候補の存在と候補集合.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');zpath=HERE.parent/'doc/TDT-v6.0_E134_実験データ.zip'
 with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(zpath) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 zpath.with_suffix('.zip.sha256').write_text(sha(zpath)+'  '+zpath.name+'\n');print('E134 COMPLETE, archive verified',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
