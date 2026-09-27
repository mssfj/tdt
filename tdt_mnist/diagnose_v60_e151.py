"""Fixed-pool finite ternary update ranking; separate proxy/objective/batch effects."""
import ast,gc,hashlib,json,os,shutil,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,setup,datasets,dump
from diagnose_v60_e127 import Evaluator,stats,key
from diagnose_v60_e134 import delta
from diagnose_v60_e150 import STAGES,LAYERS,order_edges,reference_edges,batch_ids
R=HERE/'results/e151-v60-20260926';OLD=HERE/'results/e150-v60-20260926'
RULES=['original_score','conditional_score','conditional_raw','r_ce','r_accuracy','train_accuracy','r_accuracy_direct']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pool_edges(base,qa,qb,A,reference=False):
 fn=reference_edges if reference else order_edges;orders=[[e for e in fn(base,q) if e[0]!=A[0]] for q in [qa,qb]];positions=[0,0];chosen=[]
 while len(chosen)<4:
  for i in range(2):
   while orders[i][positions[i]] in chosen:positions[i]+=1
   chosen.append(orders[i][positions[i]]);positions[i]+=1
   if len(chosen)==4:break
 return sorted(chosen)
def pick_indices(rows,shape='256'):
 return {rule:min(range(len(rows)),key=lambda i:score(rows[i],rule,shape)) for rule in RULES}
def score(row,rule,shape):
 if rule in ['original_score','conditional_score','conditional_raw']:return row['predicted'][rule]
 if rule=='r_ce':return row['r'][shape]['loss']
 if rule=='r_accuracy':return row['r'][shape]['errors']
 if rule=='train_accuracy':return -row['train']['AB'][shape]['correct_gain']
 if rule=='r_accuracy_direct':return row['direct_r']['errors']
 raise ValueError(rule)
def cpu_preflight():
 rng=np.random.default_rng(15199)
 for _ in range(200):
  b=rng.integers(-1,2,40,dtype=np.int8);qa=rng.integers(-3,4,40).astype(np.float32);qb=rng.integers(-3,4,40).astype(np.float32);A=order_edges(b,qa)[0];pool=pool_edges(b,qa,qb,A);assert pool==pool_edges(b,qa,qb,A,True) and len(set(pool))==4
  for i,d in pool:assert i!=A[0] and -1<=int(b[i])+d<=1
 return dict(passed=True,pool_cases=200)
def freeze():
 assert read(OLD/'FINAL_STATUS.json')['status']=='complete' and read(OLD/'INTEGRITY_AUDIT.json')['passed'];R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();inp=R/'inputs';inp.mkdir();todo=[Path(__file__).stem];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(p.read_text())):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 shutil.copy2(HERE/'E151_FINITE_PAIR_RANK_PROTOCOL.md',src);manifest=read(OLD/'archive_manifest.json');refs={}
 files=list((OLD/'inputs').glob('*.pt'))+[p for p in (OLD/'units').glob('*/*') if p.name in ['result.json','batches.npz','measurements.npz']]
 for p in files:
  h=sha(p);assert h==manifest[str(p.relative_to(HERE.parent))];dest=inp/p.relative_to(OLD);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);refs[str(dest.relative_to(R))]=dict(path=str(p),sha256=h)
 for n in ['experiment_v59.py','forward_coordinate_engine_v2.py','diagnose_v60_e127.py']:assert sha(HERE/n)==read(OLD/'source_hashes.json')[n]
 dump(R/'input_hashes.json',refs);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()});dump(R/'CPU_AUDIT.json',cpu_preflight())

def summarize(units):
 rows=[];availability=[];gaps=[]
 for stage in STAGES:
  us=[u for u in units if u['stage']==stage];micros=[a for u in us for a in u['anchors']]
  availability.append(dict(stage=stage,anchors=len(micros),primary_available=sum(max(p['train']['AB']['256']['correct_gain'] for p in a['candidates'])>0 for a in micros),robust_available=sum(any(all(p['train']['AB'][b]['correct_gain']>0 for b in ['256','8192']) for p in a['candidates']) for a in micros)))
  for rule in RULES:
   picks=[a['picks'][rule] for a in micros];accepted=[p for p in picks if p['accepted']];row=dict(stage=stage,rule=rule,anchors=len(micros),accepted=len(accepted),validation_improve=sum(p['validation']['256']['correct_gain']>0 for p in accepted),validation_equal=sum(p['validation']['256']['correct_gain']==0 for p in accepted),validation_worse=sum(p['validation']['256']['correct_gain']<0 for p in accepted))
   for b in ['256','8192']:
    row[f'train_{b}_gain']=sum(p['train'][b]['correct_gain'] for p in picks);row[f'validation_{b}_gain']=sum(p['validation'][b]['correct_gain'] for p in picks);row[f'missed_{b}']=sum(max(p['train']['AB'][b]['correct_gain'] for p in a['candidates'])>0 and a['candidates'][a['indices'][b][rule]]['train']['AB'][b]['correct_gain']<=0 for a in micros);row[f'regret_{b}']=sum(max(0,max(p['train']['AB'][b]['correct_gain'] for p in a['candidates']))-max(0,a['candidates'][a['indices'][b][rule]]['train']['AB'][b]['correct_gain']) for a in micros)
   rows.append(row)
  for left,right in [('conditional_score','conditional_raw'),('conditional_raw','r_ce'),('r_ce','r_accuracy'),('r_accuracy','train_accuracy'),('r_accuracy','r_accuracy_direct')]:
   gaps.append(dict(stage=stage,left=left,right=right,changed=sum(a['indices']['256'][left]!=a['indices']['256'][right] for a in micros),guarded_train_difference=sum(a['picks'][right]['train']['256']['correct_gain']-a['picks'][left]['train']['256']['correct_gain'] for a in micros),guarded_validation_difference=sum(a['picks'][right]['validation']['256']['correct_gain']-a['picks'][left]['validation']['256']['correct_gain'] for a in micros)))
 return dict(rows=rows,availability=availability,paired_rule_gaps=gaps)

@torch.no_grad()
def main():
 freeze();setup(0);started=time.perf_counter();data=datasets();ev={b:Evaluator(b) for b in [256,8192]};labels={n:d[1].cpu().numpy() for n,d in zip(['train','validation'],data[:2])};(R/'evaluations').mkdir();(R/'units').mkdir();cache=set();units=[];parents=[];seconds=dict(full_forward_and_save=0.,direct_r_forward_and_save=0.,pool_construction=0.);x,y=data[0]
 for n,yy in labels.items():np.save(R/f'{n}_labels.npy',yy)
 dump(R/'environment.json',dict(pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),preparation_seconds=time.perf_counter()-started))
 def evaluate(c,s,split):
  ident=key(c,s);ck=(ident,split)
  if ck not in cache:
   if time.perf_counter()-started>2300:raise TimeoutError('Predeclared diagnostic limit')
   t=time.perf_counter();a={}
   for b,e in ev.items():
    ls,pr=e.full(c,s,*data[0 if split=='train' else 1]);a[f'loss_{b}']=ls;a[f'pred_{b}']=pr
   np.savez_compressed(R/'evaluations'/f'{ident}-{split}.npz',codes=c.cpu().numpy(),scales=s.cpu().numpy(),**a);cache.add(ck);seconds['full_forward_and_save']+=time.perf_counter()-t
  return ident
 def arrays(ident,split):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a:return {str(b):(a[f'loss_{b}'].copy(),a[f'pred_{b}'].copy()) for b in ev}
 def differences(before,ident,split):
  after=arrays(ident,split);return {b:delta(before[b],after[b],labels[split]) for b in before}
 for seed in range(3):
  for stage in STAGES:
   cp=torch.load(R/'inputs'/'inputs'/f's{seed}-{stage}.pt',map_location='cpu',weights_only=False);c,s=cp['codes'].cuda(),cp['scales'].cuda();original=c.clone();parent=evaluate(c,s,'train');evaluate(c,s,'validation');bt=arrays(parent,'train');bv=arrays(parent,'validation');pv=stats(*bv['256'],labels['validation']);assert pv['accuracy']==cp['validation']['accuracy'] and abs(pv['loss']-cp['validation']['loss'])<1e-6;parents.append(dict(seed=seed,stage=stage,key=parent));dump(R/'parents.json',parents);zero={b:delta(bt[b],bt[b],labels['train']) for b in bt}
   for layer in LAYERS:
    start=time.perf_counter();name=f's{seed}-{stage}-l{layer:02d}';out=R/'units'/name;out.mkdir();inp=R/'inputs'/'units'/name;old=read(inp/'result.json');lo,hi=OFF[layer:layer+2];base=c[lo:hi].cpu().numpy();_,ris=batch_ids(seed,stage,layer);anchors=[]
    with np.load(inp/'measurements.npz') as meas:
     for slot,A in enumerate(old['anchors']):
      aa=tuple(A);ca=c.clone();ca[int(lo)+aa[0]]+=aa[1];after_a=ca[lo:hi].cpu().numpy();qa=meas[f'original_rerun_{slot}_q'];qb=meas[f'conditional_{slot}_q'];gb=meas[f'conditional_{slot}_g'];t=time.perf_counter();pool=pool_edges(after_a,qa,qb,aa);assert pool==pool_edges(after_a,qa,qb,aa,True);seconds['pool_construction']+=time.perf_counter()-t;ids=ris[slot];ry=labels['train'][ids];direct={};states={parent:c};direct_arrays={};a_key=evaluate(ca,s,'train');states[a_key]=ca
      def direct_r(target):
       ident=key(target,s)
       if ident not in direct:
        t=time.perf_counter();ls,pr=ev[256].full(target,s,x[ids],y[ids]);direct[ident]=stats(ls,pr,ry);direct_arrays[ident+'_loss']=ls;direct_arrays[ident+'_pred']=pr;seconds['direct_r_forward_and_save']+=time.perf_counter()-t
       return ident,direct[ident]
      direct_r(c);direct_r(ca);records=[]
      for j,B in enumerate(pool):
       keys={'A':a_key};results={'A':differences(bt,a_key,'train')}
       for label,edges in [('B',[B]),('AB',[aa,B])]:
        cc=c.clone()
        for i,d in edges:cc[int(lo)+i]+=d
        assert int((cc!=c).sum())==len(edges) and bool((cc.abs()<=1).all());ident=evaluate(cc,s,'train');states[ident]=cc;keys[label]=ident;results[label]=differences(bt,ident,'train')
       candidate=states[keys['AB']];_,dr=direct_r(candidate);full=arrays(keys['AB'],'train');rs={b:stats(ls[ids],pr[ids],ry) for b,(ls,pr) in full.items()};predicted=dict(original_score=float(qa[B[0]])*B[1],conditional_score=float(qb[B[0]])*B[1],conditional_raw=float(gb[B[0]])*B[1]);records.append(dict(slot=j,B=list(B),keys=keys,train=results,r=rs,direct_r=dr,predicted=predicted,finite_direct_ce=dr['loss']-direct[a_key]['loss']))
      tt=time.perf_counter();np.savez_compressed(out/f'direct-r-{slot}.npz',ids=ids,**direct_arrays);seconds['direct_r_forward_and_save']+=time.perf_counter()-tt;indices={b:pick_indices(records,b) for b in ['256','8192']};picks={}
      for rule in RULES:
       j=indices['256'][rule];rec=records[j];take=rec['train']['AB']['256']['correct_gain']>0;ident=rec['keys']['AB'] if take else parent;evaluate(states[ident],s,'validation');picks[rule]=dict(candidate=j,accepted=take,key=ident,train=rec['train']['AB'] if take else zero,validation=differences(bv,ident,'validation'))
      anchor=dict(slot=slot,A=A,A_key=a_key,candidates=records,indices=indices,picks=picks,direct_parent=direct[parent],direct_A=direct[a_key]);anchors.append(anchor);del states
    unit=dict(seed=seed,stage=stage,layer=layer,parent=parent,anchors=anchors,seconds=time.perf_counter()-start);dump(out/'result.json',unit);units.append(unit);assert torch.equal(c,original) and torch.equal(s.cpu(),cp['scales']);dump(R/'RUNNING.json',dict(status='diagnosing',pid=os.getpid(),completed_units=len(units),planned_units=48,seed=seed,stage=stage,layer=layer,seconds=time.perf_counter()-started));print('E151',len(units),'/48',seed,stage,layer,round(time.perf_counter()-started,1),flush=True);gc.collect()
 summary=summarize(units);summary.update(status='complete',units=48,anchors=288,pairs=1152,unique_evaluations=len(cache),timing=seconds,seconds=time.perf_counter()-started,weight_updates=0,test_evaluations=0);dump(R/'summary.json',summary);audit(units);report(summary);archive()

def audit(units):
 dump(R/'RUNNING.json',dict(status='audit',units=len(units)));labels={s:np.load(R/f'{s}_labels.npy') for s in ['train','validation']};checked=0
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h and sha(HERE/n)==h
 for n,a in read(R/'input_hashes.json').items():assert sha(R/n)==a['sha256'] and sha(Path(a['path']))==a['sha256']
 def verify(cp,c,parent,ident,split,expected):
  with np.load(R/'evaluations'/f'{ident}-{split}.npz') as a,np.load(R/'evaluations'/f'{parent}-{split}.npz') as b:
   assert np.array_equal(c,a['codes']) and np.array_equal(cp['scales'].numpy(),a['scales']);assert key(torch.from_numpy(a['codes']),torch.from_numpy(a['scales']))==ident
   for shape in ['256','8192']:assert delta((b[f'loss_{shape}'],b[f'pred_{shape}']),(a[f'loss_{shape}'],a[f'pred_{shape}']),labels[split])==expected[shape]
 for u in units:
  seed,stage,layer=u['seed'],u['stage'],u['layer'];name=f's{seed}-{stage}-l{layer:02d}';inp=R/'inputs'/'units'/name;old=read(inp/'result.json');cp=torch.load(R/'inputs'/'inputs'/f's{seed}-{stage}.pt',map_location='cpu',weights_only=False);base=cp['codes'].numpy();lo,hi=OFF[layer:layer+2];_,ris=batch_ids(seed,stage,layer)
  with np.load(inp/'measurements.npz') as meas,np.load(inp/'batches.npz') as bi:
   assert np.array_equal(bi['R'],ris)
   for anchor in u['anchors']:
    slot=anchor['slot'];A=tuple(anchor['A']);assert list(A)==old['anchors'][slot];after=base[lo:hi].copy();after[A[0]]+=A[1];qa=meas[f'original_rerun_{slot}_q'];qb=meas[f'conditional_{slot}_q'];gb=meas[f'conditional_{slot}_g'];pool=pool_edges(after,qa,qb,A,True);assert pool==[tuple(p['B']) for p in anchor['candidates']];ids=ris[slot];ry=labels['train'][ids];states={u['parent']:base};Acode=base.copy();Acode[lo+A[0]]+=A[1];assert key(torch.from_numpy(Acode),cp['scales'])==anchor['A_key']
    with np.load(R/'units'/name/f'direct-r-{slot}.npz') as direct:
     assert np.array_equal(direct['ids'],ids)
     for ident,stat in [(u['parent'],anchor['direct_parent']),(anchor['A_key'],anchor['direct_A'])]:assert stats(direct[ident+'_loss'],direct[ident+'_pred'],ry)==stat
     for p in anchor['candidates']:
      B=tuple(p['B']);assert A[0]!=B[0]
      for part,edges in [('A',[A]),('B',[B]),('AB',[A,B])]:
       c=base.copy()
       for i,d in edges:c[lo+i]+=d
       assert np.count_nonzero(c!=base)==len(edges) and np.max(np.abs(c))<=1 and np.max(np.abs(c.astype(int)-base.astype(int)))==1;ident=p['keys'][part];states[ident]=c;verify(cp,c,u['parent'],ident,'train',p['train'][part]);checked+=1
      ident=p['keys']['AB']
      with np.load(R/'evaluations'/f'{ident}-train.npz') as a:
       for shape in ['256','8192']:assert stats(a[f'loss_{shape}'][ids],a[f'pred_{shape}'][ids],ry)==p['r'][shape]
      assert stats(direct[ident+'_loss'],direct[ident+'_pred'],ry)==p['direct_r'];assert p['finite_direct_ce']==p['direct_r']['loss']-anchor['direct_A']['loss'];assert p['predicted']==dict(original_score=float(qa[B[0]])*B[1],conditional_score=float(qb[B[0]])*B[1],conditional_raw=float(gb[B[0]])*B[1])
    # Independent enumeration of each criterion, stable candidate-order ties.
    for shape in ['256','8192']:
     rows=anchor['candidates'];criteria={rule:[p['predicted'][rule] for p in rows] for rule in ['original_score','conditional_score','conditional_raw']};criteria.update(r_ce=[p['r'][shape]['loss'] for p in rows],r_accuracy=[p['r'][shape]['errors'] for p in rows],train_accuracy=[-p['train']['AB'][shape]['correct_gain'] for p in rows],r_accuracy_direct=[p['direct_r']['errors'] for p in rows]);expected={rule:sorted(range(4),key=lambda i:(values[i],i))[0] for rule,values in criteria.items()};assert expected==anchor['indices'][shape]
    for rule,pick in anchor['picks'].items():
     j=anchor['indices']['256'][rule];p=anchor['candidates'][j];take=p['train']['AB']['256']['correct_gain']>0;ident=p['keys']['AB'] if take else u['parent'];assert pick['candidate']==j and pick['accepted']==take and pick['key']==ident
     for split in ['train','validation']:verify(cp,states[ident],u['parent'],ident,split,pick[split])
  print('E151 AUDIT',seed,stage,layer,flush=True)
 assert len(units)==48 and checked==3456;stored=read(R/'summary.json');assert all(stored[k]==v for k,v in summarize(units).items());dump(R/'INTEGRITY_AUDIT.json',dict(passed=True,units=48,anchors=288,pairs=1152,single_joint_records=checked,all_pools_independently_verified=True,all_codes_and_example_reductions_verified=True,aligned_r_and_direct_r_verified=True,all_rule_choices_and_guards_verified=True,all_source_input_hashes_verified=True,parent_unchanged=True))

def report(s):
 lines=['# E151：条件付き感度順位と実際の三値変更の精度順位','','E150の48状態・288個の第1変更Aを固定再使用。各Aに元状態/条件付き感度から交互に4つの固有Bを選び、同じ候補集合で7順位を比較した。各ABは2重みの合法隣接変更。画像変換・逆伝播・STE・実学習なし。','','主R順位は同じ全train予測からR該当例を抽出し、推論形状を変えず例数の違いを比較。R単独の直接forwardは副比較として保存。全規則はBを選んだ後、同じ全train主形状の厳密精度改善guardを通す。検証はその後だけ測り、順位や採否に使わない。','','|段階|固定A数|全train主形状で改善候補あり|両形状で改善候補あり|','|---|---:|---:|---:|']
 for a in s['availability']:lines.append(f"|{a['stage']}|{a['anchors']}|{a['primary_available']}|{a['robust_available']}|")
 lines+=['','各段階72個の固定A、各4ABのみの被覆。全離散近傍の上限ではない。','','|段階|順位|採択|改善機会取り逃し 主/別|train正解差合計 主/別|検証正解差合計 主/別|採択の検証改善/同数/悪化|','|---|---|---:|---|---|---|---|']
 for a in s['rows']:lines.append(f"|{a['stage']}|{a['rule']}|{a['accepted']}|{a['missed_256']}/{a['missed_8192']}|{a['train_256_gain']:+d}/{a['train_8192_gain']:+d}|{a['validation_256_gain']:+d}/{a['validation_8192_gain']:+d}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|")
 lines+=['','正解差合計は主形状で選択・guardした独立仮変更を各段階72個で合計した記述値。終端精度ではない。取り逃しの別形状値はその形状で再順位付けし、同形状で改善候補があるのに選べない件数。主採択の別形状精度差とは区別する。train_accuracyの取り逃し0は集合内のoracle定義によるもので、実用学習の優位性の証明ではない。','','## 順位規則間の対応差','','|段階|変更前→変更後|B選択変更|guard後train正解差|guard後検証正解差|','|---|---|---:|---:|---:|']
 for a in s['paired_rule_gaps']:lines.append(f"|{a['stage']}|{a['left']} → {a['right']}|{a['changed']}|{a['guarded_train_difference']:+d}|{a['guarded_validation_difference']:+d}|")
 lines+=['','original_score/conditional_scoreは保存RMS、conditional_rawは同じ条件付き測定の生感度、r_ce/r_accuracyは同じR例の実測CE/精度、train_accuracyは全train精度、r_accuracy_directはRを独立forwardした精度。生感度も微小摂動・安定suffix代理であり、実測との差を有限幅だけの原因と断定しない。R上のCE最小と精度最大も異なる問題。規則間の差は対応比較で、独立な原因寄与の加法分解ではない。','','## 費用と範囲','',f"新規固有モデル×split評価{s['unique_evaluations']}件。全train/検証推論・保存{s['timing']['full_forward_and_save']:.1f}秒、直接R推論・保存{s['timing']['direct_r_forward_and_save']:.1f}秒、集合構築{s['timing']['pool_construction']:.3f}秒、事後監査/包装前{s['seconds']:.1f}秒。",'', '感度生成はE150保存結果の再利用であり、実装時の感度測定費用が無料になる意味ではない。全候補の実測費用も診断に含むが、この診断をそのまま効率的な学習器と呼ばない。候補集合は感度で選ばれており、外の有効候補は未評価。既使用3系列・4層の比較で、独立な288初期化ではない。','','全入力/ソースhash、独立候補列挙、4固有合法Bと2座標隣接変更、全保存予測のtrain/R/直接R集計、各規則の選択/guard、コード再構成、親不変、検証の選択不使用、ZIP CRC/SHAを監査。test/diagnostic分割・最終採用・長期実験なし。']
 body='\n'.join(lines)+'\n';(R/'README.md').write_text(body);(HERE.parent/'doc/TDT-v6.0_E151_条件付き感度と有限変更の順位.md').write_text(body)

def archive():
 dump(R/'FINAL_STATUS.json',dict(status='complete',units=48,anchors=288,pairs=1152,weight_updates=0,test_evaluations=0));dump(R/'RUNNING.json',dict(status='complete',units=48));report=HERE.parent/'doc/TDT-v6.0_E151_条件付き感度と有限変更の順位.md';files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(HERE.parent)):sha(p) for p in files};dump(R/'archive_manifest.json',manifest);files.append(R/'archive_manifest.json');dest=HERE.parent/'doc/TDT-v6.0_E151_実験データ.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(HERE.parent))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n');print('E151 COMPLETE, archive verified',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  if R.exists():dump(R/'FAILURE.json',dict(status='failed',traceback=traceback.format_exc()))
  raise
