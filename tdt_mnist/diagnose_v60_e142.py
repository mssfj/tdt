"""E142 frozen E141 candidate train-to-validation transfer diagnosis."""
import ast,csv,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump
from diagnose_v60_e127 import Evaluator,stats
from train_v60_e141 import numpy_targets
R=HERE/'results/e142-v60-20260926'
OLD=HERE/'results/e141-v60-20260926'
MODES=['batch_accuracy','full_guard','full_accuracy']
REPORT=HERE.parent/'doc/TDT-v6.0_E142_train改善と検証改善の対応.md'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def codekey(c):return hashlib.sha256(c.numpy().tobytes()).hexdigest()
def freeze():
 assert read(OLD/'FINAL_STATUS.json')['status']=='complete' and read(OLD/'INTEGRITY_AUDIT.json')['passed']
 R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();inp=R/'inputs';inp.mkdir();todo=[Path(__file__).stem];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');body=p.read_text();shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(body)):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E142_TRAIN_VALIDATION_TRANSFER_PROTOCOL.md',src)
 for n in ['train_v60_e141.py','diagnose_v60_e127.py','experiment_v59.py']:
  assert sha(HERE/n)==read(OLD/'source_hashes.json')[n]
 manifest=read(OLD/'archive_manifest.json');refs={}
 paths=[OLD/'train_labels.npy',OLD/'summary.json',OLD/'INTEGRITY_AUDIT.json',OLD/'FINAL_STATUS.json']+list((OLD/'inputs').glob('*.pt'))
 for seed in range(3):
  for mode in MODES:
   root=OLD/'runs'/f's{seed}'/mode
   paths += [root/n for n in ['steps.jsonl','gradients.npz','decision_diagnostic.json','last.pt']]+list((root/'train_evaluations').glob('*.npz'))
 for p in paths:
  h=manifest[str(p.relative_to(HERE.parent))];assert sha(p)==h;rel=p.relative_to(OLD);dest=inp/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);refs[str(rel)]=dict(path=str(p),sha256=h)
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
 counts={m:0 for m in MODES};accepted={m:0 for m in MODES}
 for seed in range(3):
  for mode in MODES:
   for r in [json.loads(t) for t in (inp/f'runs/s{seed}/{mode}/steps.jsonl').read_text().splitlines()]:
    counts[mode]+=bool(r['indices']);accepted[mode]+=r['accepted']
 assert counts==dict(batch_accuracy=233,full_guard=154,full_accuracy=27)
 assert accepted==dict(batch_accuracy=56,full_guard=27,full_accuracy=27)
 dump(R/'FROZEN_COUNTS.json',dict(selected=counts,accepted=accepted))
def rank(a):
 order=np.argsort(a,kind='stable');out=np.zeros(len(a),dtype=float);i=0
 while i<len(a):
  j=i+1
  while j<len(a) and a[order[j]]==a[order[i]]:j+=1
  out[order[i:j]]=(i+j-1)/2;i=j
 return out
def corr(x,y):
 if len(x)<2 or np.std(x)==0 or np.std(y)==0:return None
 return float(np.corrcoef(x,y)[0,1])
def transition(a,b,y):
 ac=a==y;bc=b==y;wc=int((~ac&bc).sum());cw=int((ac&~bc).sum());gain=int(bc.sum()-ac.sum());assert gain==wc-cw
 return dict(correct_gain=gain,accuracy_pp=100*gain/len(y),WC=wc,CW=cw)
def bin_name(x):return '<= -1' if x<0 else '0' if x==0 else '1' if x==1 else '2' if x==2 else '3-4' if x<=4 else '>=5'
def aggregate(rows,shape='256'):
 x=np.array([r['train'][shape]['correct_gain'] for r in rows]);y=np.array([r['validation'][shape]['correct_gain'] for r in rows]);bins=[]
 for label in ['<= -1','0','1','2','3-4','>=5']:
  ids=np.array([bin_name(int(a))==label for a in x],dtype=bool);ys=y[ids];bins.append(dict(bin=label,n=len(ys),validation_improve=int((ys>0).sum()),validation_equal=int((ys==0).sum()),validation_worse=int((ys<0).sum()),mean_validation_pp=float(ys.mean()/50) if len(ys) else None))
 return dict(n=len(rows),train_gain_sum=int(x.sum()),validation_gain_sum=int(y.sum()),validation_improve=int((y>0).sum()),validation_equal=int((y==0).sum()),validation_worse=int((y<0).sum()),pearson=corr(x,y),spearman=corr(rank(x),rank(y)),bins=bins)
def summaries(selected,panel):
 groups=[]
 def add(name,rr):
  groups.append(dict(group=name,**{b:aggregate(rr,b) for b in ['256','8192']},robust_train_improve=sum(all(r['train'][b]['correct_gain']>0 for b in ['256','8192']) for r in rr),train_sign_shape_disagreement=sum(int(np.sign(r['train']['256']['correct_gain'])!=np.sign(r['train']['8192']['correct_gain'])) for r in rr),validation_sign_shape_disagreement=sum(int(np.sign(r['validation']['256']['correct_gain'])!=np.sign(r['validation']['8192']['correct_gain'])) for r in rr)))
 for mode in MODES:
  for take in [True,False]:
   rr=[r for r in selected if r['mode']==mode and r['accepted']==take];name=f'{mode}/'+('accepted' if take else 'rejected');add(name,rr)
   for seed in range(3):add(name+f'/s{seed}',[r for r in rr if r['seed']==seed])
  rr=[r for r in panel if r['mode']==mode];add(mode+'/first16_all',rr)
  for seed in range(3):add(mode+f'/first16_all/s{seed}',[r for r in rr if r['seed']==seed])
 primary=[r for r in selected if r['mode']!='batch_accuracy' and r['accepted']];add('full_train_accepted_pooled',primary)
 add('full_train_accepted_robust_train',[r for r in primary if all(r['train'][b]['correct_gain']>0 for b in ['256','8192'])])
 return groups
@torch.no_grad()
def main():
 freeze();setup(0);start=time.perf_counter();data=datasets();ev={b:Evaluator(b) for b in [256,8192]};trainy=data[0][1].cpu().numpy();valy=data[1][1].cpu().numpy();assert np.array_equal(trainy,np.load(R/'inputs/train_labels.npy'));np.save(R/'validation_labels.npy',valy);(R/'evaluations').mkdir();cache={};selected=[];panel=[];endpoints=[];independent=[]
 dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
 def checktime():
  if time.perf_counter()-start>1800:raise TimeoutError('Predeclared diagnostic budget')
 def evaluate(c,s):
  ident=hashlib.sha256(c.numpy().tobytes()+s.cpu().numpy().tobytes()).hexdigest()
  if ident not in cache:
   checktime();pp=[];ls=[]
   for b in [256,8192]:
    losses,pred=ev[b].full(c.cuda(),s,*data[1]);pp.append(pred);ls.append(losses)
   np.savez_compressed(R/'evaluations'/f'{ident}.npz',codes=c.numpy(),scales=s.cpu().numpy(),predictions=np.stack(pp),losses=np.stack(ls));cache[ident]=np.stack(pp)
  return ident,cache[ident]
 for seed in range(3):
  parent=torch.load(R/'inputs/inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);s=parent['scales'].cuda()
  for mode in MODES:
   root=R/'inputs'/f'runs/s{seed}/{mode}';c=parent['codes'].clone();steps=[json.loads(t) for t in (root/'steps.jsonl').read_text().splitlines()];old=read(root/'decision_diagnostic.json');gr=np.load(root/'gradients.npz');trcache={};runrows=[];audited=False
   def trainpred(cc):
    k=codekey(cc)
    if k not in trcache:
     with np.load(root/'train_evaluations'/f'{k}.npz') as a:assert np.array_equal(a['codes'],cc.numpy());trcache[k]=a['predictions'].copy()
    return trcache[k]
   def pair(before,after):
    beforekey,bv=evaluate(before,s);afterkey,av=evaluate(after,s);bt,at=trainpred(before),trainpred(after)
    return dict(before=beforekey,after=afterkey,train={str(b):transition(bt[i],at[i],trainy) for i,b in enumerate([256,8192])},validation={str(b):transition(bv[i],av[i],valy) for i,b in enumerate([256,8192])})
   for r,prior in zip(steps,old,strict=True):
    step=r['step'];assert step==prior['step'];l=r['layer'];cand=c.clone();cand[r['indices']]=torch.tensor(r['values'],dtype=torch.int8);assert bool((cand.abs()<=1).all()) and bool(((cand-c).abs()<=1).all())
    if r['indices']:
     if not audited:
      for cc in [c,cand]:
       for i,b in enumerate([256,8192]):
        _,p=ev[b].full(cc.cuda(),s,*data[0]);assert np.array_equal(p,trainpred(cc)[i])
      independent.append(dict(seed=seed,mode=mode,step=step,both_shapes=True));audited=True
     rr=dict(seed=seed,mode=mode,step=step,layer=l,k=r['selected'],accepted=r['accepted'],indices=r['indices'],values=r['values'],**pair(c,cand));assert [rr['train'][str(b)]['correct_gain'] for b in [256,8192]]==prior['gain'];selected.append(rr);runrows.append(rr)
    if step<=16:
     targets=numpy_targets(c[OFF[l]:OFF[l+1]].numpy(),gr[f'q{step}'],mode,step);seen={codekey(c)}
     for k,z in enumerate(targets):
      cc=c.clone();cc[OFF[l]:OFF[l+1]]=torch.from_numpy(z);ck=codekey(cc);errors=[int((p!=trainy).sum()) for p in trainpred(cc)];assert errors==prior['all_candidate_errors'][k]
      if ck in seen:continue
      seen.add(ck);idx=torch.nonzero(cc!=c).flatten();panel.append(dict(seed=seed,mode=mode,step=step,layer=l,k=k,selected=(codekey(cand)==ck),accepted=bool(r['accepted'] and codekey(cand)==ck),indices=idx.tolist(),values=cc[idx].tolist(),**pair(c,cc)))
    if r['accepted']:c=cand
   last=torch.load(root/'last.pt',map_location='cpu',weights_only=False);assert torch.equal(c,last['codes']);endpoint=dict(seed=seed,mode=mode,**pair(parent['codes'],c));lastkey,_=evaluate(c,s)
   with np.load(R/'evaluations'/f'{lastkey}.npz') as a:
    assert stats(a['losses'][0],a['predictions'][0],valy)==last['validation']
   for split in ['train','validation']:
    for b in ['256','8192']:assert sum(r[split][b]['correct_gain'] for r in runrows if r['accepted'])==endpoint[split][b]['correct_gain']
   endpoints.append(endpoint);gr.close();dump(R/'selected_candidates.json',selected);dump(R/'first16_candidates.json',panel);dump(R/'endpoints.json',endpoints);dump(R/'RUNNING.json',dict(status='evaluating',runs_done=len(endpoints),runs_total=9,selected=len(selected),panel=len(panel),states=len(cache),pid=os.getpid()));print('E142 RUN',seed,mode,'selected',len(selected),'panel',len(panel),'seconds',time.perf_counter()-start,flush=True)
 assert len(selected)==414 and sum(r['accepted'] and r['mode']!='batch_accuracy' for r in selected)==54
 groups=summaries(selected,panel);dump(R/'summary.json',dict(groups=groups,endpoints=endpoints,selected_count=len(selected),panel_count=len(panel),validation_states=len(cache),seconds=time.perf_counter()-start,test_evaluations=0,new_training=False,adopted=False))
 audit(selected,panel,trainy,valy)
 dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,source_input_hashes=True,saved_predictions_reduction=True,selected_count=414,primary_count=54,panel_count=len(panel),all_trajectories_and_endpoints=True,accepted_deltas_telescope=True,independent_full_train_remeasurement=independent,validation_endpoints_match=True,graph_eager_first_chunk=True))
 export_csv(selected,panel);plot(selected,groups);report(groups,endpoints,len(panel));dump(R/'FINAL_STATUS.json',dict(status='complete',selected=414,primary=54,panel=len(panel),test_evaluations=0,new_training=False,adopted=False));dump(R/'RUNNING.json',dict(status='complete'));archive();print('E142 COMPLETE, archive verified',flush=True)
def audit(selected,panel,trainy,valy):
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for n,v in read(R/'input_hashes.json').items():assert sha(R/'inputs'/n)==v['sha256'] and sha(Path(v['path']))==v['sha256']
 for r in selected+panel:
  with np.load(R/'evaluations'/f"{r['before']}.npz") as a,np.load(R/'evaluations'/f"{r['after']}.npz") as b:
   c=a['codes'].copy();c[r['indices']]=r['values'];assert np.array_equal(c,b['codes']) and np.array_equal(a['scales'],b['scales'])
   for i,chunk in enumerate([256,8192]):assert transition(a['predictions'][i],b['predictions'][i],valy)==r['validation'][str(chunk)]
   root=R/'inputs'/f"runs/s{r['seed']}/{r['mode']}/train_evaluations";ak=hashlib.sha256(a['codes'].tobytes()).hexdigest();bk=hashlib.sha256(b['codes'].tobytes()).hexdigest()
   with np.load(root/f'{ak}.npz') as ta,np.load(root/f'{bk}.npz') as tb:
    for i,chunk in enumerate([256,8192]):assert transition(ta['predictions'][i],tb['predictions'][i],trainy)==r['train'][str(chunk)]
def export_csv(selected,panel):
 with (R/'candidate_deltas.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['panel','seed','mode','step','k','accepted','shape','train_gain','train_pp','validation_gain','validation_pp','train_WC','train_CW','validation_WC','validation_CW'])
  for kind,rr in [('selected',selected),('first16_all',panel)]:
   for r in rr:
    for b in ['256','8192']:
     t,v=r['train'][b],r['validation'][b];w.writerow([kind,r['seed'],r['mode'],r['step'],r['k'],r['accepted'],b,t['correct_gain'],t['accuracy_pp'],v['correct_gain'],v['accuracy_pp'],t['WC'],t['CW'],v['WC'],v['CW']])
def plot(selected,groups):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(13,4));colors=['#2375b8','#d87924'];markers=['o','s','^']
 for ax,mode,color in zip(axes[:2],MODES[1:],colors):
  rr=[r for r in selected if r['mode']==mode and r['accepted']]
  for seed in range(3):
   subset=[r for r in rr if r['seed']==seed];points={}
   for r in subset:
    pt=(r['train']['256']['accuracy_pp'],r['validation']['256']['accuracy_pp']);points[pt]=points.get(pt,0)+1
   ax.scatter([p[0] for p in points],[p[1] for p in points],s=[25+18*n for n in points.values()],marker=markers[seed],color=color,alpha=.6,label=f'seed {seed}')
  ax.axhline(0,color='gray',lw=.7);ax.plot([0,.04],[0,.04],ls='--',color='gray',lw=.8,label='equal pp gain');ax.set(title=mode,xlabel='Train accuracy change (pp)',ylabel='Validation accuracy change (pp)');ax.legend(fontsize=7)
 for i,(mode,color) in enumerate(zip(MODES[1:],colors)):
  bins=next(g for g in groups if g['group']==mode+'/accepted')['256']['bins'][2:];x=np.arange(4)+(i-.5)*.35;heights=[100*b['validation_improve']/b['n'] if b['n'] else 0 for b in bins];axes[2].bar(x,heights,width=.35,color=color,label=mode)
  for xx,h,b in zip(x,heights,bins):axes[2].text(xx,h+2,f"n={b['n']}",ha='center',fontsize=7)
 axes[2].set(xticks=np.arange(4),xticklabels=['1','2','3-4','>=5'],xlabel='Train correct-count gain',ylabel='Validation improvement (%)',ylim=(0,110));axes[2].legend(fontsize=7);fig.suptitle('E142: full-train accepted updates (descriptive, dependent observations)');fig.tight_layout();fig.savefig(R/'train_validation_transfer.png',dpi=180);fig.savefig(R/'train_validation_transfer.pdf');plt.close(fig)
def report(groups,endpoints,paneln):
 f=lambda x:'—' if x is None else f'{x:.3f}'
 lines=['# E142：train改善量と検証改善量の対応','','E141の3親×3方式を固定再生。選択済み非stay414候補、主対象は全train採否で採択した54候補。最初16試行の全非stay候補も重複排除して別集計（'+str(paneln)+'件）。新規学習・公式test・検証による採否変更なし。','','## 主対象：全train判定で採択した更新','','|方式|件数|検証改善|同数|悪化|train正解差合計|検証正解差合計|Pearson|Spearman|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name in ['full_guard/accepted','full_accuracy/accepted','full_train_accepted_pooled','full_train_accepted_robust_train']:
  a=next(g for g in groups if g['group']==name)['256'];lines.append(f"|{name}|{a['n']}|{a['validation_improve']}|{a['validation_equal']}|{a['validation_worse']}|{a['train_gain_sum']:+d}|{a['validation_gain_sum']:+d}|{f(a['pearson'])}|{f(a['spearman'])}|")
 lines+=['','正解数差=誤→正(WC)−正→誤(CW)。train50000例では1例=.002pp、検証5000例では1例=.02pp。数の大小をそのまま精度差として比較しない。相関は正の定数倍で不変。採択差合計は3軌跡の親→終端差の合計で、異なる150000例/15000例を収集したという意味ではない。','','## train改善幅別の検証対応（主形状256）','','|方式|train正解増|件数|検証改善|同数|悪化|平均検証差pp|','|---|---|---:|---:|---:|---:|---:|']
 for mode in MODES[1:]:
  for a in next(g for g in groups if g['group']==mode+'/accepted')['256']['bins']:
   lines.append(f"|{mode}|{a['bin']}|{a['n']}|{a['validation_improve']}|{a['validation_equal']}|{a['validation_worse']}|{f(a['mean_validation_pp'])}|")
 lines+=['','## 方式・親別の採択の対応','','|方式|seed|件数|検証改善/同数/悪化|Pearson|Spearman|train親→終端|検証親→終端|別形状検証親→終端|','|---|---:|---:|---|---:|---:|---:|---:|---:|']
 for e in endpoints:
  a=next(g for g in groups if g['group']==e['mode']+f"/accepted/s{e['seed']}")['256'];lines.append(f"|{e['mode']}|{e['seed']}|{a['n']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|{f(a['pearson'])}|{f(a['spearman'])}|{e['train']['256']['correct_gain']:+d}|{e['validation']['256']['correct_gain']:+d}|{e['validation']['8192']['correct_gain']:+d}|")
 lines+=['','## 対照・未採択・未選択候補（主形状256）','','|群|件数|train差合計|検証差合計|Pearson|Spearman|','|---|---:|---:|---:|---:|---:|']
 for g in groups:
  if '/s' in g['group'] or g['group'].startswith('full_train_'):continue
  a=g['256'];lines.append(f"|{g['group']}|{a['n']}|{a['train_gain_sum']:+d}|{a['validation_gain_sum']:+d}|{f(a['pearson'])}|{f(a['spearman'])}|")
 lines+=['','棄却候補/全候補の合計は仮想変更の記述集計で、連続採択した場合の終端差ではない。各候補は同じstepの変更前状態から測る。全候補パネルと選択済みパネルは重複し、合算しない。','','## 評価形状への依存','','|群|train符号不一致|検証符号不一致|別形状検証改善/同数/悪化|別形状Pearson|','|---|---:|---:|---|---:|']
 for name in ['full_guard/accepted','full_accuracy/accepted','full_train_accepted_robust_train']:
  g=next(g for g in groups if g['group']==name);a=g['8192'];lines.append(f"|{name}|{g['train_sign_shape_disagreement']}|{g['validation_sign_shape_disagreement']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|{f(a['pearson'])}|")
 lines+=['','## 範囲と監査','','これは既使用の検証5000例における転移の診断であり、未知母集団の汎化性能の確定ではない。候補と試行は系列内で依存し、初期化は3親のみ。相関/比率は記述統計、独立サンプルとしてのp値や信頼区間は出さない。改善幅binは事前固定、少数binの差で採否規則を採用しない。全train判定後の候補だけでは選択による範囲制限があるため、初回16試行全候補と分離比較。','','全入力/ソースhash、全候補の保存予測によるWC/CW集計、コード再構成、終端一致、採択差の望遠和、各run初回候補の全train両形状再測定、先頭chunk graph/eager、終端validation保存値一致を監査。PNG/PDF/CSVと例別予測を保存。一次結果：tdt_mnist/results/e142-v60-20260926/。']
 body='\n'.join(lines)+'\n';REPORT.write_text(body);(R/'README.md').write_text(body)
def archive():
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[REPORT];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E142_実験データ.zip'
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
