"""E145 frozen candidate turnover-adjusted rankings, no new model evaluations."""
import ast,csv,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,dump
R=HERE/'results/e145-v60-20260926';REPORT=HERE.parent/'doc/TDT-v6.0_E145_分類遷移の相殺と候補順位.md';POLICIES=['gain','normalized','purity'];SHAPES=['256','8192']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(x):
 order=np.argsort(x,kind='stable');out=np.zeros(len(x));i=0
 while i<len(x):
  j=i+1
  while j<len(x) and x[order[j]]==x[order[i]]:j+=1
  out[order[i:j]]=(i+j-1)/2;i=j
 return out
def corr(x,y):return None if len(x)<2 or np.std(x)==0 or np.std(y)==0 else float(np.corrcoef(x,y)[0,1])
def transition(a,b,y):
 wc=int(((a!=y)&(b==y)).sum());cw=int(((a==y)&(b!=y)).sum());return dict(WC=wc,CW=cw,G=wc-cw,F=wc+cw)
def score(r,b,policy):
 t=r['train'][b];g,f=t['G'],t['F'];return float(g) if policy=='gain' else float(g/np.sqrt(f)) if policy=='normalized' and f else float(g/f) if f else 0.
def ordered(rows,b,policy):
 rows=[r for r in rows if r['train'][b]['G']>0]
 if policy=='gain':return sorted(rows,key=lambda r:(-score(r,b,policy),r['tie']))
 return sorted(rows,key=lambda r:(-score(r,b,policy),-r['train'][b]['G'],r['train'][b]['F'],r['tie']))
def reference(rows,b,policy):
 eligible=[r for r in rows if r['train'][b]['G']>0];out=[]
 while eligible:
  best=eligible[0]
  for r in eligible[1:]:
   a,bestscore=score(r,b,policy),score(best,b,policy)
   if a>bestscore or a==bestscore and ((r['tie']<best['tie']) if policy=='gain' else ((-r['train'][b]['G'],r['train'][b]['F'],r['tie'])<(-best['train'][b]['G'],best['train'][b]['F'],best['tie']))):best=r
  out.append(best);eligible=[r for r in eligible if r is not best]
 return out
def freeze():
 R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();(R/'inputs').mkdir();todo=[Path(__file__).stem];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');body=p.read_text();shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(body)):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E145_TRANSITION_CANCELLATION_PROTOCOL.md',src);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
def main():
 freeze();start=time.perf_counter();roots={i:HERE/f'results/e{i}-v60-20260926' for i in [142,144]};manifests={};refs={};arrays={};records={};counter=0
 for exp,old in roots.items():
  assert read(old/'FINAL_STATUS.json')['status']=='complete' and read(old/'INTEGRITY_AUDIT.json')['passed'];manifests[exp]=read(old/'archive_manifest.json')
 def copy(exp,rel):
  name=f'e{exp}/{rel}';dest=R/'inputs'/name
  if name not in refs:
   if time.perf_counter()-start>1200:raise TimeoutError('Diagnostic budget')
   p=roots[exp]/rel;h=manifests[exp][str(p.relative_to(HERE.parent))];assert sha(p)==h;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);refs[name]=dict(path=str(p),sha256=h)
  return dest
 def load(exp,rel):
  k=(exp,rel)
  if k not in arrays:
   with np.load(copy(exp,rel)) as a:arrays[k]={n:a[n].copy() for n in a.files}
  return arrays[k]
 for exp in roots:
  for n in ['FINAL_STATUS.json','INTEGRITY_AUDIT.json']:copy(exp,n)
 ty=np.load(copy(142,'inputs/train_labels.npy'));vy=np.load(copy(142,'validation_labels.npy'));assert np.array_equal(ty,np.load(copy(144,'train_labels.npy'))) and np.array_equal(vy,np.load(copy(144,'validation_labels.npy')))
 for kind,file in [('selected','selected_candidates.json'),('panel','first16_candidates.json')]:
  rr=read(copy(142,file));out=[]
  for old in rr:
   a=load(142,f"evaluations/{old['before']}.npz");b=load(142,f"evaluations/{old['after']}.npz");code=a['codes'].copy();code[old['indices']]=old['values'];assert np.array_equal(code,b['codes']);base=f"inputs/runs/s{old['seed']}/{old['mode']}/train_evaluations";at=load(142,f"{base}/{hashlib.sha256(a['codes'].tobytes()).hexdigest()}.npz");bt=load(142,f"{base}/{hashlib.sha256(b['codes'].tobytes()).hexdigest()}.npz");r=dict(experiment=142,panel=kind,seed=old['seed'],unit=old['seed'],mode=old['mode'],step=old['step'],tie=old['k'],accepted=old['accepted'],train={},validation={})
   for i,shape in enumerate(SHAPES):
    for name,aa,bb,y in [('train',at,bt,ty),('validation',a,b,vy)]:
     t=transition(aa['predictions'][i],bb['predictions'][i],y);assert t['G']==old[name][shape]['correct_gain'] and t['WC']==old[name][shape]['WC'] and t['CW']==old[name][shape]['CW'];r[name][shape]=t
   out.append(r)
  records[kind]=out;dump(R/'RUNNING.json',dict(status='ingesting',panel=kind,n=len(out),pid=os.getpid()));print('E145 INGEST',kind,len(out),flush=True)
 assert len(records['selected'])==414 and len(records['panel'])==864
 arrays.clear();confirm=[];endpoint_audits=[]
 for unit in range(6):
  parent=torch.load(copy(144,f'inputs/s{unit//2}.pt'),map_location='cpu',weights_only=False)
  for mode in ['full_guard','quarters_guard']:
   base=f'runs/u{unit}/{mode}';steps=[json.loads(t) for t in copy(144,base+'/steps.jsonl').read_text().splitlines()];diagnostics={r['step']:r for r in read(copy(144,base+'/decision_diagnostic.json'))};c=parent['codes'].numpy().copy();run=[]
   def pred(cc,split):return load(144,base+f"/diagnostic_predictions/{hashlib.sha256(cc.tobytes()).hexdigest()}-{split}.npz")
   for step in steps:
    if not step['accepted']:continue
    candidate=c.copy();candidate[step['indices']]=step['values'];assert np.all(np.abs(candidate)<=1) and np.all(np.abs(candidate.astype(int)-c.astype(int))<=1);r=dict(experiment=144,panel='confirmation',seed=unit//2,unit=unit,mode=mode,step=step['step'],tie=step['step'],accepted=True,train={},validation={})
    for name,y in [('train',ty),('validation',vy)]:
     a,b=pred(c,name),pred(candidate,name);assert np.array_equal(a['codes'],c) and np.array_equal(b['codes'],candidate)
     for i,shape in enumerate(SHAPES):
      r[name][shape]=transition(a['predictions'][i],b['predictions'][i],y);assert r[name][shape]['G']==diagnostics[step['step']][name+'_gain'][i]
    confirm.append(r);run.append(r);c=candidate
   last=torch.load(copy(144,base+'/last.pt'),map_location='cpu',weights_only=False);assert np.array_equal(last['codes'].numpy(),c)
   for name,y in [('train',ty),('validation',vy)]:
    a,b=pred(parent['codes'].numpy(),name),pred(c,name)
    for i,shape in enumerate(SHAPES):assert sum(r[name][shape]['G'] for r in run)==transition(a['predictions'][i],b['predictions'][i],y)['G']
   endpoint_audits.append(dict(unit=unit,mode=mode,accepted=len(run),passed=True));arrays.clear();dump(R/'RUNNING.json',dict(status='confirmation_ingest',runs_done=len(endpoint_audits),pid=os.getpid()))
 assert len(confirm)==77;records['confirmation']=confirm;dump(R/'input_hashes.json',refs);dump(R/'candidate_features.json',records)
 selections=[]
 for shape in SHAPES:
  for policy in POLICIES:
   for mode in ['batch_accuracy','full_guard','full_accuracy']:
    for seed in range(3):
     for step in range(1,17):
      rr=[r for r in records['panel'] if r['mode']==mode and r['seed']==seed and r['step']==step];ranked=ordered(rr,shape,policy);assert [a['tie'] for a in ranked]==[a['tie'] for a in reference(rr,shape,policy)];chosen=ranked[:1]
      selections.append(dict(panel='same_state',mode=mode,unit=seed,seed=seed,step=step,shape=shape,policy=policy,n=len(chosen),selected=[a['tie'] for a in chosen],validation_gain=float(sum(a['validation'][shape]['G'] for a in chosen))))
   for mode in ['full_guard','quarters_guard']:
    for unit in range(6):
     rr=[r for r in confirm if r['mode']==mode and r['unit']==unit];ranked=ordered(rr,shape,policy);assert [a['tie'] for a in ranked]==[a['tie'] for a in reference(rr,shape,policy)];k=max(1,len(ranked)//2) if ranked else 0;chosen=ranked[:k]
     selections.append(dict(panel='fixed_count',mode=mode,unit=unit,seed=unit//2,step=None,shape=shape,policy=policy,n=k,selected=[a['tie'] for a in chosen],validation_gain=float(np.mean([a['validation'][shape]['G'] for a in chosen])) if k else 0.))
 dump(R/'selections.json',selections);comparisons=[]
 for policy in POLICIES[1:]:
  result=dict(policy=policy,shapes={})
  for shape in SHAPES:
   group={}
   for panel,mode in [('same_state',None),('fixed_count','full_guard'),('fixed_count','quarters_guard')]:
    rr=[a for a in selections if a['panel']==panel and a['shape']==shape and a['policy']==policy and (mode is None or a['mode']==mode)];diffs=[]
    for a in rr:
     control=next(b for b in selections if b['panel']==panel and b['shape']==shape and b['policy']=='gain' and b['mode']==a['mode'] and b['unit']==a['unit'] and b['step']==a['step']);assert a['n']==control['n'];diffs.append(dict(seed=a['seed'],unit=a['unit'],mode=a['mode'],step=a['step'],gain=(a['validation_gain']-control['validation_gain']),changed=a['selected']!=control['selected']))
    name=panel if mode is None else mode;group[name]=dict(n=len(diffs),mean_validation_pp=float(np.mean([d['gain'] for d in diffs])/50),parent_pp=[float(np.mean([d['gain'] for d in diffs if d['seed']==seed])/50) for seed in range(3)],changed=sum(d['changed'] for d in diffs),differences=diffs)
   group['passed']=bool(all(group[k]['mean_validation_pp']>1e-12 and min(group[k]['parent_pp'])>=-1e-12 for k in ['same_state','full_guard']));result['shapes'][shape]=group
  result['learning_comparison_candidate']=all(result['shapes'][b]['passed'] for b in SHAPES);comparisons.append(result)
 associations=[]
 for kind,rr in records.items():
  for mode in sorted({r['mode'] for r in rr}):
   for shape in SHAPES:
    sub=[r for r in rr if r['mode']==mode and r['train'][shape]['G']>0];y=np.array([r['validation'][shape]['G'] for r in sub]);metrics={}
    for policy in POLICIES+['negative_turnover']:
     x=np.array([-r['train'][shape]['F'] if policy=='negative_turnover' else score(r,shape,policy) for r in sub]);metrics[policy]=dict(pearson=corr(x,y),spearman=corr(rank(x),rank(y)))
    strata={}
    for r in sub:strata.setdefault((r['unit'],r['train'][shape]['G']),[]).append(r)
    xs=[];ys=[];ns=0
    for a in strata.values():
     x=np.array([-r['train'][shape]['F'] for r in a]);v=np.array([r['validation'][shape]['G'] for r in a])
     if len(a)<2 or np.std(x)==0:continue
     xs.extend((x-x.mean()).tolist());ys.extend((v-v.mean()).tolist());ns+=1
    associations.append(dict(panel=kind,mode=mode,shape=shape,n=len(sub),metrics=metrics,same_run_gain_strata=ns,residual_n=len(xs),residual_negative_turnover_correlation=corr(np.array(xs),np.array(ys))))
 dump(R/'summary.json',dict(comparisons=comparisons,associations=associations,counts={k:len(v) for k,v in records.items()},seconds=time.perf_counter()-start,new_training=False,new_inference=False,test_evaluations=0,adopted=False));dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,all_WC_CW_recomputed=True,input_source_hashes=True,reference_rankings=True,same_count_comparisons=True,endpoint_audits=endpoint_audits))
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for n,v in refs.items():assert sha(R/'inputs'/n)==v['sha256']
 export(records);plot(comparisons);report(comparisons,associations);dump(R/'FINAL_STATUS.json',dict(status='complete',learning_comparison_candidates=[a['policy'] for a in comparisons if a['learning_comparison_candidate']],new_training=False,new_inference=False,test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete'));archive();print('E145 COMPLETE, archive verified',flush=True)
def export(records):
 with (R/'candidate_features.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['panel','mode','unit','seed','step','tie','accepted','shape','G','F','normalized','purity','validation_gain'])
  for kind,rr in records.items():
   for r in rr:
    for b in SHAPES:w.writerow([kind,r['mode'],r['unit'],r['seed'],r['step'],r['tie'],r['accepted'],b,r['train'][b]['G'],r['train'][b]['F'],score(r,b,'normalized'),score(r,b,'purity'),r['validation'][b]['G']])
def plot(comparisons):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,key,title in zip(axes,['same_state','full_guard'],['E142 same-state candidate choice','E144 full_guard fixed-count filtering']):
  for i,b in enumerate(SHAPES):ax.bar(np.arange(2)+(i-.5)*.3,[a['shapes'][b][key]['mean_validation_pp'] for a in comparisons],width=.3,label='shape '+b)
  ax.axhline(0,color='gray',lw=.8);ax.set(xticks=np.arange(2),xticklabels=['G / sqrt(F)','G / F'],title=title,ylabel='Validation pp difference vs gain ranking');ax.legend()
 fig.suptitle('E145: frozen candidates, not simulated training trajectories');fig.tight_layout();fig.savefig(R/'turnover_ranking.png',dpi=180);fig.savefig(R/'turnover_ranking.pdf');plt.close(fig)
def report(comparisons,associations):
 lines=['# E145：分類遷移の相殺と候補順位','','G=正解化WC−誤分類化CW、F=WC+CW。純増Gに対して、G/sqrt(F)とG/Fを固定比較。Fは予測クラスが変わる全例数ではなく正誤が変わる例数。新規学習・推論なし。E142選択414/初回16試行全候補864、E144採択77件を保存例別予測から再集計した。パネル間は重複するので合算しない。','','## 同じ候補に適用した順位変更','','|指標|形状|E142同一step差pp|親別差pp|E144対照採択の同数選択差pp|親別差pp|次学習比較候補|','|---|---|---:|---|---:|---|---|']
 for a in comparisons:
  for b in SHAPES:
   q=a['shapes'][b];p=q['same_state'];v=q['full_guard'];lines.append(f"|{a['policy']}|{b}|{p['mean_validation_pp']:+.6f}|{[round(x,6) for x in p['parent_pp']]}|{v['mean_validation_pp']:+.6f}|{[round(x,6) for x in v['parent_pp']]}|{a['learning_comparison_candidate']}|")
 lines+=['','E142は各run/stepの同一候補から1個（正のGがなければstay）を選択し、144step全体で平均。E144は各run内で正のGの採択済み候補の上位半数を各指標で残す。同一runで個数を揃え、残した候補の平均検証差をrun単位で比較。両表の母数・解釈は異なり合算しない。更新を飛ばした新たな軌跡の最終精度を予測する数値ではない。','','## 純増とrunの差を除いた相殺数の関係','','|パネル|方式|形状|正のG件数|同run・同G層数|対象件数|−Fと検証差の層内相関|','|---|---|---|---:|---:|---:|---:|']
 for a in associations:
  c=a['residual_negative_turnover_correlation'];v='未定義' if c is None else f'{c:.4f}';lines.append(f"|{a['panel']}|{a['mode']}|{a['shape']}|{a['n']}|{a['same_run_gain_strata']}|{a['residual_n']}|{v}|")
 lines+=['','正の相関なら同じrun・純増の中で相殺数の少ない候補ほど検証差が良い方向。対象はFにばらつきのある2候補以上の層に限る。主指標それぞれのPearson/Spearman、4分割採択の同数フィルタ、全選択記録はsummary/selectionsに保存。','','次の学習比較候補の条件は、同一step対照差平均>0・全親平均非悪化とE144 full_guard同数比較平均>0・全親平均非悪化を主/副形状双方で満たすこと。2指標を試す探索的診断で最終精度の採用基準ではない。E142/E144は既使用3親と同じ検証集合であり、未知データによる独立再現ではない。系列と候補の依存・範囲制限があるのでp値/CIは出さない。検証は採否に使わず、閾値を結果で調整しない。','','全使用予測/コードを元archive_manifest SHA照合して複写、全WC/CW再集計、E144採択コード/終端/採択差望遠和、別実装順位/同数比較、入力ソースhash、ZIPを監査。公式test/diagnosticなし。図PNG/PDF、候補CSV、例別予測を保存。一次results/e145-v60-20260926/。']
 body='\n'.join(lines)+'\n';REPORT.write_text(body);(R/'README.md').write_text(body)
def archive():
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[REPORT];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E145_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n')
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
