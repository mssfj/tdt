"""Automatic independent replay, comparison, and archive after all eight long runs."""
import csv,hashlib,json,shutil,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import initial,OFF,SHAPES
from layer_group_proposals import KS,GROUPS
H=Path(__file__).resolve().parent;B=H.parent;R=H/'results/e133-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):(R/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def audit_runs():
 torch.set_num_threads(1)
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for n,h in read(R/'input_hashes.json').items():assert sha(R/n)==h
 assert read(R/'PREFLIGHT_REFERENCE.json')['passed'];rows=[]
 for seed,mode in [(s,m) for s in [1,2] for m in ['direct_control','e62_memory','moment_control','e104_initial_pooled']]:
  out=R/'runs'/f's{seed}'/mode;s=read(out/'summary.json');cfg=s['config'];assert s['status']=='complete' and cfg['seconds']==3600 and cfg['seed']==seed and read(out/'INITIAL_GRAPH_AUDIT.json')['passed']
  cps={p.stem:torch.load(p,map_location='cpu',weights_only=False) for p in out.glob('*.pt')};c0,scale=initial(seed);assert torch.equal(cps['initial']['codes'],c0)
  for cp in cps.values():assert torch.equal(cp['scales'],scale)
  stages=cfg['stages'];codes=c0.numpy().copy();accepted=changes=work=step=0
  def check(i):
   for cp in cps.values():
    if cp['step']==i:assert np.array_equal(codes,cp['codes'].numpy())
  check(0)
  counts=[[0]*16 for _ in stages]
  with (out/'steps.jsonl').open() as f:
   for line in f:
    r=json.loads(line);step+=1;assert r['step']==step;st=stages[r['stage']];ix=np.array(r['indices'],dtype=int);v=np.array(r['values'],dtype=np.int8);n=len(ix)
    group=GROUPS[(step-1)%len(GROUPS)] if st['kind']=='pooled' else [(step-1)%16];assert r['group']==list(group)
    for l in group:counts[r['stage']][l]+=1
    allowed=np.concatenate([np.arange(OFF[l],OFF[l+1]) for l in group]);assert np.isin(ix,allowed).all();assert len(set(ix))==n and n<=r['k']==KS[int(np.argmin(r['selection_losses']))]
    assert np.all(np.abs(v)<=1) and np.all(np.abs(v.astype(int)-codes[ix])==1)
    take=bool(n and r['guard_losses'][1]<r['guard_losses'][0]);assert take==r['accepted']
    if take:codes[ix]=v;accepted+=1;changes+=n
    b=st['batch'];work+=sum(b*16+(129*b*(15-l) if st['kind'] in ['direct','memory'] else 2*SHAPES[l][0]*b*(15-l)) for l in group)+7*b*16+(2*b*16 if n else 0);check(step)
  assert (step,accepted,changes,work)==(s['steps'],s['accepted'],s['changes'],s['work'])
  for sid,st in enumerate(stages):
   start=cps['initial' if sid==0 else f'stage-{sid}-start'];end=cps['last' if sid==len(stages)-1 else f'stage-{sid}-end']
   for l,a in enumerate(start['evidence']):
    if st['kind']=='memory':assert not a['seen'].any() and np.isinf(a['evidence']).all() and (a['states']==3).all()
    elif st['kind'] in ['moment','pooled']:
     for k in ['first','second']:
      expected=cps[f'stage-{sid-1}-end']['evidence'][l][k] if st['carry'] else torch.zeros_like(a[k]);assert torch.equal(a[k],expected)
     assert a['t']==(cps[f'stage-{sid-1}-end']['evidence'][l]['t'] if st['carry'] else 0)
     assert end['evidence'][l]['t']==a['t']+counts[sid][l]
  metrics=list(csv.DictReader((out/'metrics.csv').open()));best=metrics[0]
  for r in metrics[1:]:
   if float(r['loss'])<float(best['loss'])-1e-7:best=r
  assert int(best['step'])==s['best_step']==cps['best']['step'];assert abs(float(best['loss'])-s['best_validation']['loss'])<1e-12;assert float(best['accuracy'])==s['best_validation']['accuracy']
  assert float(metrics[-1]['seconds'])>=3600 and int(metrics[-1]['step'])==step;assert float(metrics[-1]['loss'])==s['final_validation']['loss'];assert cps['last']['validation']==s['final_validation']
  rows.append(dict(seed=seed,mode=mode,best=s['best_validation'],last=s['final_validation'],steps=step,accepted=accepted,changes=changes,seconds=s['loop_seconds'],preparation_seconds=s['preparation_seconds']))
 return rows
def finish_e133():
 rows=audit_runs();by={(r['seed'],r['mode']):r for r in rows};comparisons=[]
 for candidate,control in [('e62_memory','direct_control'),('e104_initial_pooled','moment_control')]:
  diffs=[dict(seed=seed,**{k:{'accuracy_pp':100*(by[seed,candidate][k]['accuracy']-by[seed,control][k]['accuracy']),'ce_delta':by[seed,candidate][k]['loss']-by[seed,control][k]['loss']} for k in ['last','best']}) for seed in [1,2]]
  mean={k:{q:float(np.mean([d[k][q] for d in diffs])) for q in ['accuracy_pp','ce_delta']} for k in ['last','best']};passed=mean['last']['accuracy_pp']>=.04-1e-9 and all(d['last']['accuracy_pp']>=-1e-9 for d in diffs)
  comparisons.append(dict(candidate=candidate,control=control,differences=diffs,confirmation_mean=mean,accuracy_replication_passed=passed))
 for seed in [0,1,2]:assert read(R/'diagnostics'/f's{seed}'/'INTEGRITY_AUDIT.json')['passed']
 save('summary.json',dict(status='complete',runs=rows,comparisons=comparisons,test_evaluations=0,adopted=False));save('INTEGRITY_AUDIT.json',dict(passed=True,runs=8,full_checkpoint_replay=True,statistics_transfers_verified=True,selection_guard_work_verified=True,ce_selection_verified=True,input_source_hashes_verified=True,diagnostic_audits_passed=True))
 save('FINAL_STATUS.json',dict(status='complete',runs=8,replicated_candidates=[r['candidate'] for r in comparisons if r['accuracy_replication_passed']],test_evaluations=0,adopted=False))
 lines=['# E133：長期追加seed確認とCE・margin診断','','初期化seed1/2、4条件各3600秒の8run。seed0は発見結果として別扱い。主指標は固定終端精度、CE-bestは別指標。test0。','','|候補|確認seed終端精度平均差pp|終端CE平均差|CE-best精度平均差pp|CE-best CE平均差|精度再現判定|','|---|---:|---:|---:|---:|---|']
 for r in comparisons:
  m=r['confirmation_mean'];lines.append(f"|{r['candidate']}|{m['last']['accuracy_pp']:+.3f}|{m['last']['ce_delta']:+.8f}|{m['best']['accuracy_pp']:+.3f}|{m['best']['ce_delta']:+.8f}|{r['accuracy_replication_passed']}|")
 lines+=['','規則：確認seed1/2の平均終端精度差+.04pp以上、両seed非悪化。CE悪化を拒否条件にしない。少数seed・利用済みvalidationであり、母集団優位や最終採択は主張しない。seed0を確認平均へ混ぜていない。','','|seed|方式|終端精度%|終端CE|CE-best精度%|CE-best CE|','|---:|---|---:|---:|---:|---:|']
 for r in rows:lines.append(f"|{r['seed']}|{r['mode']}|{100*r['last']['accuracy']:.2f}|{r['last']['loss']:.8f}|{100*r['best']['accuracy']:.2f}|{r['best']['loss']:.8f}|")
 old=read(R/'inputs/E132_summary.json');lines+=['','発見seed0の終端差（別集計）：']
 for c in old['comparisons']:lines.append(f"- {c['mode']}: {c['last']['accuracy_pp']:+.3f}pp、CE差{c['last']['ce_delta']:+.8f}")
 lines+=['','## 例別診断','']
 for seed in [0,1,2]:
  lines += [f'### seed{seed}','',(R/'diagnostics'/f's{seed}'/'README.md').read_text()]
 lines+=['','全checkpoint再構成・統計移行・S/G採否/work・CSV選択・入力/ソースhashを独立監査。E132と同一の全段階数値監査を参照し、追加run初回graph/eager一致と統計復元を確認した。過去監査を今回再測定とは呼ばない。','', 'E66はseed0保存モデルの評価chunk256/1024/8192のみ。追加長期学習は実行していない。E104診断はtrain/validationの例別CE・logit・marginを保存。選択・方式・checkpointを診断結果で変更していない。','', '一次結果：tdt_mnist/results/e133-v60-20260924/。全run・全step・checkpoint/RNG/統計・例別配列・凍結ソース・入力・監査・ZIP/SHA256を保存。']
 report=B/'doc/TDT-v6.0_E133_長期追加seedとmargin診断.md';report.write_text('\n'.join(lines)+'\n');(R/'README.md').write_text('\n'.join(lines)+'\n');save('RUNNING.json',dict(status='complete',runs=8))
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.name not in ['archive_manifest.json','run.log'])+[report];manifest={str(p.relative_to(B)):sha(p) for p in files};save('archive_manifest.json',manifest);files.append(R/'archive_manifest.json');archive=B/'doc/TDT-v6.0_E133_実験データ.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(B))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n');print('E133 COMPLETE, archive verified',flush=True)
if __name__=='__main__':finish_e133()
