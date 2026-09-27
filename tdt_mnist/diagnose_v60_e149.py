"""Frozen, matched two-coordinate interaction diagnostic; no optimization."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump
from diagnose_v60_e127 import Evaluator,stats,key
from diagnose_v60_e134 import delta
R=HERE/'results/e149-v60-20260926'
OLD=HERE/'results/e134-v60-20260925'
FAMILIES=['adjacent','dispersed','swap']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
 assert read(OLD/'FINAL_STATUS.json')['status']=='complete' and read(OLD/'INTEGRITY_AUDIT.json')['passed']
 R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();inp=R/'inputs';inp.mkdir();todo=[Path(__file__).stem];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(p.read_text())):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E149_PAIR_INTERACTION_PROTOCOL.md',src)
 refs={};manifest=read(OLD/'archive_manifest.json')
 for seed in range(3):
  p=OLD/'inputs'/f's{seed}.pt';target=inp/p.name;assert sha(p)==manifest[str(p.relative_to(HERE.parent))];shutil.copy2(p,target);refs[str(target.relative_to(R))]=dict(path=str(p),sha256=sha(p))
  for layer in range(16):
   p=OLD/'units'/f's{seed}-l{layer:02d}'/'proposal.npz';assert sha(p)==manifest[str(p.relative_to(HERE.parent))];target=inp/f's{seed}-l{layer:02d}.npz';shutil.copy2(p,target);refs[str(target.relative_to(R))]=dict(path=str(p),sha256=sha(p))
 for n in ['experiment_v59.py','forward_coordinate_engine_v2.py','diagnose_v60_e127.py']:
  assert sha(HERE/n)==read(OLD/'source_hashes.json')[n]
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})

def pairs(base,q,seed,layer):
 left=np.where(base>-1,-q,np.inf);right=np.where(base<1,q,np.inf);directions=np.where(left<=right,-1,1);cost=np.minimum(left,right);order=np.lexsort((np.arange(len(q)),cost));order=order[cost[order]<0][:32];assert len(order)>=17
 def make(i,j,di,dj):return dict(indices=[int(i),int(j)],deltas=[int(di),int(dj)],predicted_cost=float(float(q[i])*di+float(q[j])*dj))
 out={'adjacent':[make(i,j,directions[i],directions[j]) for i,j in order[:12].reshape(6,2)]}
 choices=[(i,j) for i in order[:16] for j in order[16:32]];rr=np.random.default_rng(1490000+100*seed+layer);out['dispersed']=[make(*choices[k],directions[choices[k][0]],directions[choices[k][1]]) for k in rr.choice(len(choices),6,replace=False)]
 choices=[]
 for v in [-1,0]:
  up=np.flatnonzero(base==v);down=np.flatnonzero(base==v+1);up=up[np.lexsort((up,q[up]))][:16];down=down[np.lexsort((down,-q[down]))][:16]
  choices += [make(i,j,1,-1) for i in up for j in down]
 choices.sort(key=lambda a:(a['predicted_cost'],*a['indices']));out['swap']=choices[:6]
 assert all(len(v)==6 for v in out.values())
 # Independent enumeration verifies the ordinary ranking and exchange shortlist.
 ref=sorted(range(len(base)),key=lambda i:(min(-float(q[i]) if base[i]>-1 else float('inf'),float(q[i]) if base[i]<1 else float('inf')),i))
 assert ref[:len(order)]==order.tolist()
 for family,ps in out.items():
  codes=[]
  for p in ps:
   i,j=p['indices'];assert i!=j;z=base.copy();z[p['indices']]+=np.asarray(p['deltas'],dtype=np.int8);assert np.all(np.abs(z)<=1) and np.count_nonzero(z!=base)==2
   if family=='swap':assert np.array_equal(np.bincount(z+1,minlength=3),np.bincount(base+1,minlength=3))
   codes.append(z.tobytes())
  assert len(set(codes))==6
 return out

def interaction(a,b,ab):
 return {shape:dict(synergy=a[shape]['correct_gain']<=0 and b[shape]['correct_gain']<=0 and ab[shape]['correct_gain']>0,accuracy_interaction=ab[shape]['correct_gain']-a[shape]['correct_gain']-b[shape]['correct_gain'],ce_interaction=ab[shape]['ce_delta']-a[shape]['ce_delta']-b[shape]['ce_delta']) for shape in ['256','8192']}

@torch.no_grad()
def main():
 freeze();setup(0);started=time.perf_counter();data=datasets();evaluators={b:Evaluator(b) for b in [256,8192]};labels={n:d[1].cpu().numpy() for n,d in zip(['train','validation'],data[:2])};(R/'evaluations').mkdir();(R/'units').mkdir();cache={};units=[];evaluation_seconds=0.;construction_seconds=0.;parents=[]
 for n,y in labels.items():np.save(R/f'{n}_labels.npy',y)
 dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
 def evaluate(c,s,split):
  nonlocal evaluation_seconds
  ident=key(c,s);ck=(ident,split)
  if ck not in cache:
   if time.perf_counter()-started>2300:raise TimeoutError('Diagnostic time budget exhausted')
   t=time.perf_counter();arrays={};ds=data[0 if split=='train' else 1]
   for b,ev in evaluators.items():
    ls,pr=ev.full(c,s,*ds);arrays[f'loss_{b}']=ls;arrays[f'pred_{b}']=pr
   np.savez_compressed(R/'evaluations'/f'{ident}-{split}.npz',codes=c.cpu().numpy(),scales=s.cpu().numpy(),**arrays);cache[ck]=True;evaluation_seconds+=time.perf_counter()-t
  return ident
 def arrays(ident,split):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a:return {str(b):(a[f'loss_{b}'].copy(),a[f'pred_{b}'].copy()) for b in evaluators}
 def diffs(before,ident,split):
  after=arrays(ident,split);return {b:delta(before[b],after[b],labels[split]) for b in before}
 for seed in range(3):
  cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);c,s=cp['codes'].cuda(),cp['scales'].cuda();original=c.clone();parent=evaluate(c,s,'train');evaluate(c,s,'validation');bt=arrays(parent,'train');bv=arrays(parent,'validation');pv=stats(*bv['256'],labels['validation']);assert pv['accuracy']==cp['validation']['accuracy'] and abs(pv['loss']-cp['validation']['loss'])<1e-6;parents.append(dict(seed=seed,key=parent));dump(R/'parents.json',parents)
  for layer in range(16):
   begin=time.perf_counter();out=R/'units'/f's{seed}-l{layer:02d}';out.mkdir();lo,hi=OFF[layer:layer+2];base=c[lo:hi].cpu().numpy()
   with np.load(R/'inputs'/f's{seed}-l{layer:02d}.npz') as p:q=p['score_p'].copy();normal=p['baseline'].copy()
   t=time.perf_counter();families=pairs(base,q,seed,layer);construction=time.perf_counter()-t;construction_seconds+=construction;records=[];states={parent:c};zero={b:delta(bt[b],bt[b],labels['train']) for b in bt}
   for family,ps in families.items():
    for slot,p in enumerate(ps):
     keys={};results={}
     for name,positions in [('A',[0]),('B',[1]),('AB',[0,1])]:
      cc=c.clone()
      for pos in positions:cc[int(lo)+p['indices'][pos]]+=p['deltas'][pos]
      assert int((cc!=c).sum())==len(positions) and bool((cc.abs()<=1).all());ident=evaluate(cc,s,'train');states[ident]=cc;keys[name]=ident;results[name]=diffs(bt,ident,'train')
     inter=interaction(results['A'],results['B'],results['AB']);records.append(dict(family=family,slot=slot,**p,keys=keys,train=results,interaction=inter,robust_synergy=all(v['synergy'] for v in inter.values())))
   normals=[]
   for k,z in zip([1,2,4,8,16,32],normal):
    cc=c.clone();cc[lo:hi]=torch.from_numpy(z).cuda();ident=evaluate(cc,s,'train');states[ident]=cc;normals.append(dict(k=k,key=ident,train=diffs(bt,ident,'train')))
   assert records[0]['keys']['AB']==normals[1]['key']
   picks={}
   for family in FAMILIES+['nested']:
    candidates=[(parent,zero)]+([(a['keys']['AB'],a['train']['AB']) for a in records if a['family']==family] if family!='nested' else [(a['key'],a['train']) for a in normals]);ident,tr=max(candidates,key=lambda a:a[1]['256']['correct_gain']);evaluate(states[ident],s,'validation');picks[family]=dict(key=ident,train=tr,validation=diffs(bv,ident,'validation'))
   u=dict(seed=seed,layer=layer,parent=parent,pairs=records,nested=normals,picks=picks,construction_seconds=construction,available_negative_coordinates=int((np.minimum(np.where(base>-1,-q,np.inf),np.where(base<1,q,np.inf))<0).sum()),seconds=time.perf_counter()-begin);dump(out/'result.json',u);units.append(u);assert torch.equal(c,original);dump(R/'RUNNING.json',dict(status='diagnosing',pid=os.getpid(),completed_units=len(units),planned_units=48,seed=seed,layer=layer,seconds=time.perf_counter()-started));print('E149',len(units),'/48',round(time.perf_counter()-started,1),flush=True);del states;gc.collect()
 summary=summarize(units);summary.update(status='complete',units=48,pair_slots=864,unique_evaluations=len(cache),evaluation_seconds=evaluation_seconds,construction_seconds=construction_seconds,seconds=time.perf_counter()-started,weight_updates=0,test_evaluations=0);dump(R/'summary.json',summary);audit(units,parents);report(summary);archive()

def summarize(units):
 rows=[]
 def robust(d):return all(d[b]['correct_gain']>0 for b in ['256','8192'])
 for seed in range(3):
  us=[u for u in units if u['seed']==seed]
  for f in FAMILIES:
   ps=[p for u in us for p in u['pairs'] if p['family']==f];row=dict(seed=seed,family=f,slots=len(ps),robust_synergy=sum(p['robust_synergy'] for p in ps),robust_improving=sum(robust(p['train']['AB']) for p in ps),positive_accuracy_interaction=sum(p['interaction']['256']['accuracy_interaction']>0 for p in ps),nonzero_ce_interaction=sum(abs(p['interaction']['256']['ce_interaction'])>1e-7 for p in ps))
   row['outside_nested_units']=sum(not any(robust(p['train']) for p in u['nested']) and any(robust(p['train']['AB']) for p in u['pairs'] if p['family']==f) for u in us)
   row['outside_adjacent_units']=sum(not any(robust(p['train']['AB']) for p in u['pairs'] if p['family']=='adjacent') and any(robust(p['train']['AB']) for p in u['pairs'] if p['family']==f) for u in us)
   for shape in ['256','8192']:
    for split in ['train','validation']:
     row[f'{split}_{shape}_gain']=sum(u['picks'][f][split][shape]['correct_gain'] for u in us)
     row[f'{split}_{shape}_vs_adjacent']=sum(u['picks'][f][split][shape]['correct_gain']-u['picks']['adjacent'][split][shape]['correct_gain'] for u in us)
   rows.append(row)
 gates=[]
 for f in FAMILIES[1:]:
  rr=[r for r in rows if r['family']==f];synergy=sum(r['robust_synergy'] for r in rr)>=3 and sum(r['robust_synergy']>0 for r in rr)>=2;coverage=sum(r['outside_nested_units']>0 for r in rr)>=2;primary=sum(r['train_256_vs_adjacent'] for r in rr)/48;alternate=sum(r['train_8192_vs_adjacent'] for r in rr)/48;gain=primary>0 and alternate>0 and all(r['train_256_vs_adjacent']>=0 for r in rr)
  gates.append(dict(family=f,synergy_passed=synergy,coverage_passed=coverage,matched_gain_passed=gain,mean_train_gain_vs_adjacent=primary,mean_alternate_train_gain_vs_adjacent=alternate,passed=bool(synergy and coverage and gain)))
 passed=[g for g in gates if g['passed']];selected=max(passed,key=lambda g:min(g['mean_train_gain_vs_adjacent'],g['mean_alternate_train_gain_vs_adjacent']))['family'] if passed else None
 return dict(rows=rows,gates=gates,learning_candidate=selected,validation_used_to_select=False)

def audit(units,parents):
 dump(R/'RUNNING.json',dict(status='audit',units=len(units)));labels={s:np.load(R/f'{s}_labels.npy') for s in ['train','validation']};lookup={p['seed']:p['key'] for p in parents};checked=0
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h and sha(HERE/n)==h
 for n,r in read(R/'input_hashes.json').items():assert sha(R/n)==r['sha256'] and sha(Path(r['path']))==r['sha256']
 def verify(cp,codes,parent,ident,split,expected):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a,np.load(R/'evaluations'/f'{parent}-{split}.npz') as b:
   assert np.array_equal(codes,a['codes']) and np.array_equal(cp['scales'].numpy(),a['scales']);assert key(torch.from_numpy(a['codes']),torch.from_numpy(a['scales']))==ident
   for shape in ['256','8192']:
    got=delta((b[f'loss_{shape}'],b[f'pred_{shape}']),(a[f'loss_{shape}'],a[f'pred_{shape}']),labels[split]);assert got==expected[shape]
 for u in units:
  seed,layer=u['seed'],u['layer'];cp=torch.load(R/'inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);base=cp['codes'].numpy();lo,hi=OFF[layer:layer+2];parent=lookup[seed];codes={parent:base}
  with np.load(R/'inputs'/f's{seed}-l{layer:02d}.npz') as a:ps=pairs(base[lo:hi],a['score_p'],seed,layer);normal=a['baseline'].copy()
  for p in u['pairs']:
   ref=ps[p['family']][p['slot']];assert all(p[k]==ref[k] for k in ref)
   for name,positions in [('A',[0]),('B',[1]),('AB',[0,1])]:
    c=base.copy()
    for pos in positions:c[lo+p['indices'][pos]]+=p['deltas'][pos]
    assert np.count_nonzero(c!=base)==len(positions) and np.max(np.abs(c.astype(int)-base.astype(int)))==1 and np.max(np.abs(c))<=1
    if p['family']=='swap' and name=='AB':assert np.array_equal(np.bincount(base+1,minlength=3),np.bincount(c+1,minlength=3))
    ident=p['keys'][name];verify(cp,c,parent,ident,'train',p['train'][name]);codes[ident]=c;checked+=1
   ii=interaction(p['train']['A'],p['train']['B'],p['train']['AB']);assert ii==p['interaction'] and all(v['synergy'] for v in ii.values())==p['robust_synergy']
  for r,z in zip(u['nested'],normal):
   c=base.copy();c[lo:hi]=z;verify(cp,c,parent,r['key'],'train',r['train']);codes[r['key']]=c
  for f,pick in u['picks'].items():
   rows=[(parent,0)]+([(p['keys']['AB'],p['train']['AB']['256']['correct_gain']) for p in u['pairs'] if p['family']==f] if f!='nested' else [(p['key'],p['train']['256']['correct_gain']) for p in u['nested']]);best=max(rows,key=lambda a:a[1])[0];assert best==pick['key']
   for split in ['train','validation']:verify(cp,codes[best],parent,best,split,pick[split])
  assert u['pairs'][0]['keys']['AB']==u['nested'][1]['key']
  print('E149 AUDIT',seed,layer,flush=True)
 assert len(units)==48 and checked==2592
 stored=read(R/'summary.json');assert all(stored[k]==v for k,v in summarize(units).items())
 dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,units=48,pairs=864,single_and_joint_records=checked,all_codes_reconstructed=True,all_example_reductions_verified=True,selection_train_only_verified=True,source_input_hashes_verified=True,swap_histograms_preserved=True,baseline_k2_identical=True,graph_eager_first_chunk_verified=True))

def report(s):
 lines=['# E149：三値2座標変更の相互作用','','固定後半親3個×16層=48状態。各方式6ペア・各2重み変更。単独A/Bと同時ABを同じ全trainで測定。逆伝播/STE/潜在重み/画像変換/実学習なし。E134保存感度を再使用し感度測定差を除く。','','|親|方式|ペア数|両形状で単独非改善・同時改善|両形状で同時改善|現行nested外のみ改善の状態|同数対照外のみ改善の状態|','|---:|---|---:|---:|---:|---:|---:|']
 for r in s['rows']:lines.append(f"|{r['seed']}|{r['family']}|{r['slots']}|{r['robust_synergy']}|{r['robust_improving']}|{r['outside_nested_units']}|{r['outside_adjacent_units']}|")
 lines+=['','adjacent=感度順位1–2,...,11–12の6ペア、dispersed=上位1–16と17–min(32,負cost座標数)の異順位ペア6個、swap=隣接三値交換の感度和上位6個。現行nested参照はk1/2/4/8/16/32で変更数が異なる。同数対照はadjacent。単独が非改善で同時改善することは探索上の非加法性を示すが、正解判定の閾値とネットワーク内部の相互作用の原因分離ではない。','','|親|方式|train選択の正解差合計 主/別|対同数対照のtrain差 主/別|選択候補の検証正解差合計 主/別|','|---:|---|---|---|---|']
 for r in s['rows']:lines.append(f"|{r['seed']}|{r['family']}|{r['train_256_gain']:+d}/{r['train_8192_gain']:+d}|{r['train_256_vs_adjacent']:+d}/{r['train_8192_vs_adjacent']:+d}|{r['validation_256_gain']:+d}/{r['validation_8192_gain']:+d}|")
 lines+=['','各層を同じ親から評価した仮想変更の合計であり、連続学習の精度差ではない。全trainを使う楽観的な候補選択の診断値で、候補ごとの検証結果を使って再選択しない。','','|方式|相互作用条件|現行集合外の機会条件|同数候補の改善条件|短期学習候補|','|---|---|---|---|---|']
 for g in s['gates']:lines.append(f"|{g['family']}|{g['synergy_passed']}|{g['coverage_passed']}|{g['matched_gain_passed']}|{g['passed']}|")
 lines += ['',f"次の学習比較候補：{s['learning_candidate']}。検証値で方式を選んでいない。",'',f"固有モデル×split評価{s['unique_evaluations']}件、候補構築{s['construction_seconds']:.3f}秒、推論・保存{s['evaluation_seconds']:.1f}秒、事後監査/包装前{s['seconds']:.1f}秒。候補枠は等しいが単独状態共有・重複キャッシュにより実評価費用は異なる。学習比較では追加費用も含める。",'', 'E135の単独分解/多様化、E126/E129の単独CE実測順位とは、同じペアを単独/同時対応評価する点が異なる。初期/中期/別課題の結果を示すものではない。']
 if s['learning_candidate'] is None:lines+=['','事前の機構確認基準未達。短期学習へ自動移行しない。相互作用が存在することと、それを低費用で拾えて汎化に結びつくことを分ける。候補集合内の未発見を組合せ全体の不存在と解釈しない。']
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E149_三値更新の相互作用診断.md').write_text(body)

def archive():
 s=read(R/'summary.json');dump(R/'FINAL_STATUS.json',dict(status='complete',units=48,pairs=864,learning_candidate=s['learning_candidate'],weight_updates=0,test_evaluations=0));dump(R/'RUNNING.json',dict(status='complete',units=48))
 report=HERE.parent/'doc/TDT-v6.0_E149_三値更新の相互作用診断.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E149_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E149 COMPLETE, archive verified',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
