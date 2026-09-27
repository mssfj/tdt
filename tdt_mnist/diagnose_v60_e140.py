"""Frozen endpoint transitions and all selected E139 counterfactual updates."""
import ast,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,setup,datasets,dump
from margin_decision_evaluator import MarginEvaluator
from diagnose_v60_e127 import key
R=HERE/'results/e140-v60-20260926'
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
 shutil.copy2(HERE/'E140_SOFTPLUS_TRANSITIONS_PROTOCOL.md',src);refs={};models=[];traces=[]
 def copy(old,relative,name):
  p=old/relative;h=read(old/'archive_manifest.json')[str(p.relative_to(HERE.parent))];assert sha(p)==h;shutil.copy2(p,inp/name);refs[name]=dict(path=str(p),sha256=h);return name
 for exp in [138,139]:
  old=HERE/f'results/e{exp}-v60-20260925';assert read(old/'INTEGRITY_AUDIT.json')['passed'] and read(old/'FINAL_STATUS.json')['status']=='complete';assert sha(HERE/'margin_decision_evaluator.py')==read(old/'source_hashes.json')['margin_decision_evaluator.py']
  if exp==138:
   for seed in range(3):models.append(dict(name=f'parent-s{seed}',parent_seed=seed,experiment='parent',file=copy(old,f'inputs/s{seed}.pt',f'parent-s{seed}.pt')))
  for unit in range(3 if exp==138 else 6):
   parent=unit if exp==138 else unit//2;folder=f'runs/s{unit}' if exp==138 else f'runs/u{unit}'
   for mode in ['control','softplus']:
    name=f'e{exp}-u{unit}-{mode}';models.append(dict(name=name,parent_seed=parent,experiment=exp,unit=unit,mode=mode,file=copy(old,f'{folder}/{mode}/last.pt',name+'.pt')))
    if exp==139:traces.append(dict(name=name,parent_seed=parent,unit=unit,mode=mode,steps=copy(old,f'{folder}/{mode}/steps.jsonl',name+'-steps.jsonl'),last=name+'.pt'))
 assert len(models)==21 and len(traces)==12
 dump(R/'models.json',models);dump(R/'traces.json',traces);dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
def metrics(a,y):
 scores,p=a;return dict(accuracy=float((p==y).mean()),correct=int((p==y).sum()),ce=float(scores[:,0].astype(float).mean()),softplus=float(scores[:,1].astype(float).mean()))
def difference(a,b,y):
 ac=a[1]==y;bc=b[1]==y;d=b[0].astype(float)-a[0].astype(float);groups={}
 for name,mask in [('CC',ac&bc),('WC',~ac&bc),('CW',ac&~bc),('WW',~ac&~bc)]:groups[name]=dict(n=int(mask.sum()),ce_contribution=float(d[mask,0].sum()/len(y)),softplus_contribution=float(d[mask,1].sum()/len(y)))
 gain=int(bc.sum()-ac.sum());assert gain==groups['WC']['n']-groups['CW']['n']
 return dict(correct_gain=gain,accuracy_pp=100*gain/len(y),ce_delta=float(d[:,0].mean()),softplus_delta=float(d[:,1].mean()),groups=groups)
def category(r):
 a,b=[r[str(c)]['correct_gain'] for c in [256,8192]]
 return 'improving' if a>0 and b>0 else 'worsening' if a<0 and b<0 else 'unchanged' if a==0 and b==0 else 'shape_dependent'
def aggregates(records):
 result=[]
 for mode in ['control','softplus']:
  for accepted in [True,False]:
   rs=[r for r in records if r['mode']==mode and r['accepted']==accepted];cats={k:sum(category(r['train'])==k for r in rs) for k in ['improving','worsening','unchanged','shape_dependent']};objective='ce_delta' if mode=='control' else 'softplus_delta'
   cats.update(mode=mode,accepted=accepted,n=len(rs),objective_improves_but_accuracy_worsens=sum(category(r['train'])=='worsening' and all(r['train'][str(c)][objective]<-1e-7 for c in [256,8192]) for r in rs),objective_worsens_and_accuracy_worsens=sum(category(r['train'])=='worsening' and all(r['train'][str(c)][objective]>1e-7 for c in [256,8192]) for r in rs));result.append(cats)
 return result
@torch.no_grad()
def main():
 freeze();setup(0);t=time.perf_counter();data=datasets();start=time.perf_counter();ev={b:MarginEvaluator(b) for b in [256,8192]};labels={split:data[i][1].cpu().numpy() for i,split in enumerate(['train','validation'])};(R/'evaluations').mkdir();cache={};endpoints={};pairs=[];records=[];replays=[]
 dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_seconds=start-t))
 for split,y in labels.items():np.save(R/f'{split}_labels.npy',y)
 def load(ident,split):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a:return {str(b):(a[f'scores{b}'].copy(),a[f'pred{b}'].copy()) for b in [256,8192]}
 def evaluate(c,s,split,independent=False):
  ident=key(c,s);ck=(ident,split)
  if ck not in cache:
   if time.perf_counter()-start>1800:raise TimeoutError('Predeclared diagnostic time limit')
   x,y=data[0 if split=='train' else 1];arrays={};summary={}
   for b in [256,8192]:
    scores,p=ev[b].scores(c,s,x,y,independent=independent);arrays[f'scores{b}']=scores;arrays[f'pred{b}']=p;summary[str(b)]=metrics((scores,p),labels[split])
   np.savez_compressed(R/'evaluations'/f'{ident}-{split}.npz',codes=c.cpu().numpy(),scales=s.cpu().numpy(),**arrays);cache[ck]=summary
  elif independent:
   saved=load(ident,split)
   for b in [256,8192]:
    scores,p=ev[b].scores(c,s,*data[0 if split=='train' else 1],independent=True);assert np.array_equal(scores,saved[str(b)][0]) and np.array_equal(p,saved[str(b)][1])
  return ident
 def compare(before,after,split):
  a,b=load(before,split),load(after,split);return {shape:difference(a[shape],b[shape],labels[split]) for shape in ['256','8192']}
 for model in read(R/'models.json'):
  cp=torch.load(R/'inputs'/model['file'],map_location='cpu',weights_only=False);c,s=cp['codes'].cuda(),cp['scales'].cuda();ident=evaluate(c,s,'train');evaluate(c,s,'validation');v=cache[ident,'validation']['256'];assert v['accuracy']==cp['validation']['accuracy'] and abs(v['ce']-cp['validation']['loss'])<1e-6
  endpoints[model['name']]=dict(**model,key=ident,train=cache[ident,'train'],validation=cache[ident,'validation']);dump(R/'RUNNING.json',dict(status='endpoints',pid=os.getpid(),done=len(endpoints),total=21));print('E140 ENDPOINT',len(endpoints),model['name'],flush=True)
 for exp in [138,139]:
  for unit in range(3 if exp==138 else 6):
   a=endpoints[f'e{exp}-u{unit}-control'];b=endpoints[f'e{exp}-u{unit}-softplus'];parent=endpoints[f"parent-s{a['parent_seed']}"]
   pairs.append(dict(experiment=exp,unit=unit,parent_seed=a['parent_seed'],control_key=a['key'],softplus_key=b['key'],parent_key=parent['key'],**{split:compare(a['key'],b['key'],split) for split in ['train','validation']},control_vs_parent={split:compare(parent['key'],a['key'],split) for split in ['train','validation']},softplus_vs_parent={split:compare(parent['key'],b['key'],split) for split in ['train','validation']}))
 dump(R/'endpoints.json',endpoints);dump(R/'endpoint_comparisons.json',pairs)
 for trace in read(R/'traces.json'):
  cp=torch.load(R/'inputs'/f"parent-s{trace['parent_seed']}.pt",map_location='cpu',weights_only=False);c,s=cp['codes'].cuda(),cp['scales'].cuda();parent_key=evaluate(c,s,'train');count=0;accepted_rows=[]
  for step,line in enumerate((R/'inputs'/trace['steps']).read_text().splitlines(),1):
   r=json.loads(line);assert r['step']==step;ix=np.array(r['indices'],dtype=np.int64);values=torch.tensor(r['values'],dtype=torch.int8,device='cuda');which='ce' if trace['mode']=='control' else 'softplus';selected=min(range(len(r['selection'][0][which])),key=lambda j:(r['selection'][0][which][j],j));assert selected==r['selected'];gs=r['guard'];take=bool(len(ix) and gs and gs[0][which][1]<gs[0][which][0]);assert take==r['accepted']
   if not len(ix):continue
   assert len(set(ix))==len(ix);candidate=c.clone();candidate[ix]=values;assert bool((candidate.abs()<=1).all()) and bool(((candidate-c).abs()<=1).all()) and bool(((candidate-c)[ix].abs()==1).all())
   before=evaluate(c,s,'train');after=evaluate(candidate,s,'train',independent=(count==0));diff=compare(before,after,'train');row=dict(trace=trace['name'],unit=trace['unit'],mode=trace['mode'],step=step,indices=r['indices'],values=r['values'],before=before,after=after,accepted=take,train=diff);records.append(row);count+=1
   if take:c.copy_(candidate);accepted_rows.append(row)
   if len(records)%20==0:dump(R/'RUNNING.json',dict(status='replay',pid=os.getpid(),candidates=len(records),total=462,trace=trace['name'],step=step));print('E140 CANDIDATES',len(records),'/462',flush=True)
  last=torch.load(R/'inputs'/trace['last'],map_location='cpu',weights_only=False);assert torch.equal(c.cpu(),last['codes']) and torch.equal(s.cpu(),last['scales']);end=evaluate(c,s,'train');total=compare(parent_key,end,'train')
  for b in ['256','8192']:
   for field in ['correct_gain','ce_delta','softplus_delta']:assert abs(sum(r['train'][b][field] for r in accepted_rows)-total[b][field])<1e-10
  replays.append(dict(trace=trace['name'],nonstay=count,accepted=len(accepted_rows),end_matches=True,telescoping_verified=True));print('E140 REPLAY COMPLETE',trace['name'],flush=True)
 assert len(records)==462 and sum(r['accepted'] for r in records)==155
 dump(R/'candidate_comparisons.json',records);dump(R/'replays.json',replays);dump(R/'summary.json',dict(status='complete',models=21,candidates=462,accepted=155,rejected=307,aggregates=aggregates(records),endpoint_comparisons=pairs,seconds=time.perf_counter()-start,unique_split_evaluations=len(cache),weight_updates_new=0,test_evaluations=0))
 audit(records,pairs,labels);report();archive()

def audit(records,pairs,labels):
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for n,v in read(R/'input_hashes.json').items():assert sha(R/'inputs'/n)==v['sha256'] and sha(Path(v['path']))==v['sha256']
 def check(before,after,split,result):
  with np.load(R/'evaluations'/f'{before}-{split}.npz') as a,np.load(R/'evaluations'/f'{after}-{split}.npz') as b:
   for chunk in [256,8192]:
    pa=a[f'pred{chunk}'];pb=b[f'pred{chunk}'];y=labels[split];r=result[str(chunk)];counts={k:0 for k in ['CC','WC','CW','WW']}
    masks={'CC':(pa==y)&(pb==y),'WC':(pa!=y)&(pb==y),'CW':(pa==y)&(pb!=y),'WW':(pa!=y)&(pb!=y)}
    gain=int(np.count_nonzero(pb==y)-np.count_nonzero(pa==y));assert gain==r['correct_gain']==r['groups']['WC']['n']-r['groups']['CW']['n']
    for key,mask in masks.items():
     assert np.count_nonzero(mask)==r['groups'][key]['n']
     for col,field in [(0,'ce'),(1,'softplus')]:
      d=b[f'scores{chunk}'][:,col].astype(float)-a[f'scores{chunk}'][:,col].astype(float);assert abs(d[mask].sum()/len(y)-r['groups'][key][field+'_contribution'])<1e-12
    for col,field in [(0,'ce'),(1,'softplus')]:assert abs((b[f'scores{chunk}'][:,col].astype(float)-a[f'scores{chunk}'][:,col].astype(float)).mean()-r[field+'_delta'])<1e-12
 for row in records:
  check(row['before'],row['after'],'train',row['train'])
  with np.load(R/'evaluations'/f"{row['before']}-train.npz") as a,np.load(R/'evaluations'/f"{row['after']}-train.npz") as b:
   c=a['codes'].copy();c[row['indices']]=row['values'];assert np.array_equal(c,b['codes']) and np.array_equal(a['scales'],b['scales'])
 for row in pairs:
  for split in ['train','validation']:
   check(row['control_key'],row['softplus_key'],split,row[split]);check(row['parent_key'],row['control_key'],split,row['control_vs_parent'][split]);check(row['parent_key'],row['softplus_key'],split,row['softplus_vs_parent'][split])
 dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,models=21,candidates=462,source_input_hashes=True,saved_array_transition_reduction=True,candidate_codes_reconstructed=True,replayed_endpoints_match=True,accepted_delta_telescoping=True,first_candidate_per_run_full_numpy=True,all_first_chunk_graph_eager=True,saved_validation_matches=True))
def report():
 s=read(R/'summary.json');lines=['# E140：softplusの分類遷移と採否診断','','保存モデル21件とE139の選択済み非stay候補462件（採択155/棄却307）を固定して再評価。学習/testなし。精度が主指標、CEとsoftplusは補助。','','## 終端の対応差（主chunk256）','','|実験|unit|親seed|train正解数差|validation正解化|validation誤分類化|validation正解数差|別形状の正解数差|','|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in s['endpoint_comparisons']:
  v=r['validation']['256'];lines.append(f"|{r['experiment']}|{r['unit']}|{r['parent_seed']}|{r['train']['256']['correct_gain']:+d}|{v['groups']['WC']['n']}|{v['groups']['CW']['n']}|{v['correct_gain']:+d}|{r['validation']['8192']['correct_gain']:+d}|")
 lines+=['','E138発見3組とE139追加6組は分離。各例のCE/softplus寄与と親から各終端への差はendpoint_comparisons.jsonに保存。','','## guardに渡った候補の全train精度','','|方式|採択か|件数|両形状改善|両形状悪化|両方同数|形状依存|目的改善・精度悪化|目的悪化・精度悪化|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in s['aggregates']:lines.append(f"|{r['mode']}|{r['accepted']}|{r['n']}|{r['improving']}|{r['worsening']}|{r['unchanged']}|{r['shape_dependent']}|{r['objective_improves_but_accuracy_worsens']}|{r['objective_worsens_and_accuracy_worsens']}|")
 lines+=['','精度改善/悪化は全train正解数差が両形状で同方向に非ゼロの場合。目的差はCE（control）またはsoftplus、±1e−7の境界。目的が片形状だけ改善/近傍等の場合は最後2列に含まれない。採択155件・棄却307件の分母を区別する。','','全trainはS/Gを含む経験目的であり、未知母集団に対する誤採否率ではない。候補別validation評価はしていない。validationは固定保存モデルだけで、個々の更新の汎化機序を推定しない。Sでstay、未選択nested候補、候補集合外は対象外。','','全12runの実軌跡を復元し終端コード一致、採択更新の正解数/CE/softplus差の和が終端差に一致。入力/ソースhash、初回候補全trainの独立NumPy、先頭chunk graph/eager、保存配列からの遷移/目的差集計を監査。E138/E139の採用判定を変更しない。',f"\n評価時間（最終監査/包装前）{s['seconds']:.1f}秒。一次結果tdt_mnist/results/e140-v60-20260926/。"]
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E140_softplusの分類遷移と採否診断.md').write_text(body)
def archive():
 dump(R/'FINAL_STATUS.json',dict(status='complete',models=21,candidates=462,accepted=155,rejected=307,weight_updates_new=0,test_evaluations=0,adopted=False));dump(R/'RUNNING.json',dict(status='complete',candidates=462))
 report=HERE.parent/'doc/TDT-v6.0_E140_softplusの分類遷移と採否診断.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E140_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E140 COMPLETE, archive verified',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
