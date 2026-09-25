"""Frozen per-example CE/margin decomposition and evaluation-shape sensitivity."""
import json,hashlib,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import matrices,dump
from forward_coordinate_engine_v2 import model_forward

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(z,y):
 z=z.astype(np.float64);m=z.max(1);ce=m+np.log(np.exp(z-m[:,None]).sum(1))-z[np.arange(len(y)),y];other=z.copy();other[np.arange(len(y)),y]=-np.inf
 return ce,z.argmax(1),z[np.arange(len(y)),y]-other.max(1)
@torch.no_grad()
def evaluate(ck,data,chunk):
 c,s=ck['codes'].cuda(),ck['scales'].cuda();mat=matrices(c,s);x,y=data;zs=[];ces=[]
 for start in range(0,len(x),chunk):
  z=model_forward(x[start:start+chunk],mat,'relu');zs.append(z.cpu().numpy());ces.append(F.cross_entropy(z,y[start:start+chunk],reduction='none').cpu().numpy())
 z=np.concatenate(zs);ce=np.concatenate(ces);labels=y.cpu().numpy();ref,p,margin=stats(z,labels);assert np.max(np.abs(ref-ce))<1e-5
 return dict(logits=z,losses=ce,labels=labels,predictions=p,margin=margin)
def summary(a):return dict(accuracy=float((a['predictions']==a['labels']).mean()),errors=int((a['predictions']!=a['labels']).sum()),loss=float(a['losses'].astype(float).mean()),n=len(a['labels']))
def decompose(a,b):
 y=a['labels'];assert np.array_equal(y,b['labels']);c=a['predictions']==y;e=b['predictions']==y;d=b['losses'].astype(float)-a['losses'].astype(float);md=b['margin']-a['margin'];pd=np.exp(-b['losses'].astype(float))-np.exp(-a['losses'].astype(float));n=len(y);groups={}
 for key,mask in [('CC',c&e),('WC',~c&e),('CW',c&~e),('WW',~c&~e)]:
  groups[key]=dict(n=int(mask.sum()),ce_contribution=float(d[mask].sum()/n),ce_decreased=int((d[mask]<0).sum()),ce_increased=int((d[mask]>0).sum()),improvement_mass=float(-np.minimum(d[mask],0).sum()/n),worsening_mass=float(np.maximum(d[mask],0).sum()/n),mean_margin_change=float(md[mask].mean()) if mask.any() else None,margin_change_quantiles=np.quantile(md[mask],[0,.25,.5,.75,1]).tolist() if mask.any() else None,mean_true_probability_change=float(pd[mask].mean()) if mask.any() else None)
 assert sum(g['n'] for g in groups.values())==n;assert abs(sum(g['ce_contribution'] for g in groups.values())-d.mean())<1e-12
 err=int((~e).sum()-(~c).sum());assert err==groups['CW']['n']-groups['WC']['n'];mass=np.maximum(d,0);order=np.sort(mass)[::-1]
 return dict(ce_delta=float(d.mean()),error_delta=err,accuracy_pp=-100*err/n,groups=groups,worsening_concentration={str(f):float(order[:max(1,int(n*f))].sum()/mass.sum()) if mass.sum()>0 else None for f in [.001,.01]})
@torch.no_grad()
def diagnose(root,seed,model_paths,data,shapes):
 out=root/'diagnostics'/f's{seed}';out.mkdir(parents=True,exist_ok=False);t=time.perf_counter();cache={};values=[];pairs=[]
 for name,path in model_paths.items():
  ck=torch.load(path,map_location='cpu',weights_only=False)
  for split,dataset in [('train',data[0]),('validation',data[1])]:
   for chunk in shapes:
    a=evaluate(ck,dataset,chunk);cache[name,split,chunk]=a;st=summary(a)
    if split=='validation' and chunk==256:assert st['accuracy']==ck['validation']['accuracy'] and abs(st['loss']-ck['validation']['loss'])<1e-6
    np.savez_compressed(out/f'{name}-{split}-b{chunk}.npz',**a);values.append(dict(model=name,checkpoint_sha256=sha(path),split=split,chunk=chunk,**st))
 for candidate in ['e104_initial_pooled','e66_batch2048']:
  for point in ['last','best']:
   cn=f'{candidate}-{point}';bn=f'moment_control-{point}'
   if cn not in model_paths:continue
   for split in ['train','validation']:
    for chunk in shapes:pairs.append(dict(candidate=candidate,point=point,split=split,chunk=chunk,**decompose(cache[bn,split,chunk],cache[cn,split,chunk])))
 # Independent check from saved logits and target labels, separate reduction identity.
 for r in pairs:
  with np.load(out/f"{r['candidate']}-{r['point']}-{r['split']}-b{r['chunk']}.npz") as b,np.load(out/f"moment_control-{r['point']}-{r['split']}-b{r['chunk']}.npz") as a:
   y=a['labels'];pa=np.argmax(a['logits'],axis=1);pb=np.argmax(b['logits'],axis=1);la=stats(a['logits'],y)[0];lb=stats(b['logits'],y)[0]
   assert r['error_delta']==int((pb!=y).sum()-(pa!=y).sum());assert abs((lb-la).mean()-r['ce_delta'])<1e-6
   for key,mask in [('CC',(pa==y)&(pb==y)),('WC',(pa!=y)&(pb==y)),('CW',(pa==y)&(pb!=y)),('WW',(pa!=y)&(pb!=y))]:assert int(mask.sum())==r['groups'][key]['n'] and abs((lb[mask]-la[mask]).sum()/len(y)-r['groups'][key]['ce_contribution'])<1e-6
 agreements=[]
 for name in model_paths:
  for split in ['train','validation']:
   for chunk in shapes:
    a=cache[name,split,256];b=cache[name,split,chunk];agreements.append(dict(model=name,split=split,chunk=chunk,prediction_disagreements=int((a['predictions']!=b['predictions']).sum())))
 dump(out/'summary.json',dict(status='complete',seed=seed,models=values,comparisons=pairs,shape_prediction_disagreements=agreements,seconds=time.perf_counter()-t))
 dump(out/'INTEGRITY_AUDIT.json',dict(passed=True,numpy_logits_ce_verified=True,saved_validation_verified=True,partition_identities_verified=True,independent_saved_logit_audit=True))
 write_report(out,seed,values,pairs)
 print('E133 DIAGNOSTIC COMPLETE',seed,flush=True)
def write_report(out,seed,values,pairs):
 lines=[f'# E133 例別診断 seed{seed}','','|候補|checkpoint|split|chunk|精度差pp|誤分類差|CE差|','|---|---|---|---:|---:|---:|---:|']
 for r in pairs:lines.append(f"|{r['candidate']}|{r['point']}|{r['split']}|{r['chunk']}|{r['accuracy_pp']:+.3f}|{r['error_delta']:+d}|{r['ce_delta']:+.9f}|")
 for r in pairs:
  if r['candidate']!='e104_initial_pooled' or r['chunk']!=256:continue
  lines += ['',f"## E104 {r['point']} {r['split']} 主chunk256",'','|群|件数|CE寄与|平均margin変化|','|---|---:|---:|---:|']
  for k,g in r['groups'].items():lines.append(f"|{k}|{g['n']}|{g['ce_contribution']:+.9f}|{g['mean_margin_change']}|")
 if seed==0:
  focus=[r for r in pairs if r['candidate']=='e66_batch2048' and r['point']=='last' and r['split']=='validation'];robust=all(r['accuracy_pp']>0 for r in focus)
  lines+=['',f"E66終端の微小精度差：{'検査した形状では正方向維持' if robust else '形状に頑健な正方向とは言えない'}。追加seedは今回自動実行しない。"]
 lines+=['','CC=正解維持、WC=正解化、CW=誤分類化、WW=誤分類維持。CE寄与は全例数で割り4群の和が総差。marginは真ラベルlogit−最大競合logit。群平均で個別機序を断定しない。testなし、利用済みvalidationの固定モデル診断。']
 (out/'README.md').write_text('\n'.join(lines)+'\n')
