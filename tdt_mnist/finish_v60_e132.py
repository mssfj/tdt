"""Automatic independent replay, comparison, and archive after all five long runs."""
import csv,hashlib,json,shutil,zipfile
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import initial,OFF,SHAPES
from layer_group_proposals import KS,GROUPS
H=Path(__file__).resolve().parent;B=H.parent;R=H/'results/e132-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):(R/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def finish():
 torch.set_num_threads(1)
 for n,h in read(R/'source_hashes.json').items():assert sha(R/'sources'/n)==h
 for n,h in read(R/'input_hashes.json').items():assert sha(R/n)==h
 assert read(R/'PREFLIGHT.json')['passed'];rows=[]
 for mode in ['direct_control','e62_memory','moment_control','e66_batch2048','e104_initial_pooled']:
  out=R/'runs'/mode;s=read(out/'summary.json');cfg=s['config'];assert s['status']=='complete' and cfg['seconds']==3600
  cps={p.stem:torch.load(p,map_location='cpu',weights_only=False) for p in out.glob('*.pt')};c0,scale=initial(0);assert torch.equal(cps['initial']['codes'],c0)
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
  rows.append(dict(mode=mode,best=s['best_validation'],last=s['final_validation'],steps=step,accepted=accepted,changes=changes,seconds=s['loop_seconds'],preparation_seconds=s['preparation_seconds']))
 by={r['mode']:r for r in rows};comp=[]
 for mode,control in [('e62_memory','direct_control'),('e66_batch2048','moment_control'),('e104_initial_pooled','moment_control')]:
  d={k:{'accuracy_pp':100*(by[mode][k]['accuracy']-by[control][k]['accuracy']),'ce_delta':by[mode][k]['loss']-by[control][k]['loss']} for k in ['last','best']};comp.append(dict(mode=mode,control=control,**d,next_seed_candidate=d['last']['accuracy_pp']>=.04-1e-9))
 save('INTEGRITY_AUDIT.json',dict(passed=True,runs=5,all_checkpoints_replayed=True,statistics_transfers_verified=True,selection_guard_and_work_verified=True,ce_selection_verified=True,hashes_verified=True))
 save('summary.json',dict(status='complete',runs=rows,comparisons=comp,test_evaluations=0,adopted=False));save('FINAL_STATUS.json',dict(status='complete',runs=5,next_seed_candidates=[r['mode'] for r in comp if r['next_seed_candidate']],additional_seeds_started=False,test_evaluations=0,adopted=False))
 lines=['# E132：原初期化からの固定1時間比較','','全5条件、初期化seed0、各3600秒。一次指標は終端精度、CE-bestは別指標。CE停滞による早期終了なし。test0。','','|方式|終端精度%|終端CE|CE-best精度%|CE-best CE|学習秒|','|---|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f"|{r['mode']}|{100*r['last']['accuracy']:.2f}|{r['last']['loss']:.8f}|{100*r['best']['accuracy']:.2f}|{r['best']['loss']:.8f}|{r['seconds']:.2f}|")
 lines+=['','|候補−対応対照|終端精度差pp|終端CE差|CE-best精度差pp|CE-best CE差|追加seed候補|','|---|---:|---:|---:|---:|---|']
 for r in comp:lines.append(f"|{r['mode']} − {r['control']}|{r['last']['accuracy_pp']:+.3f}|{r['last']['ce_delta']:+.8f}|{r['best']['accuracy_pp']:+.3f}|{r['best']['ce_delta']:+.8f}|{r['next_seed_candidate']}|")
 lines+=['','E62は直接辺方式との比較。E66/E104はmoment_controlとの比較。違う系列間の絶対差だけで寄与を認定しない。E104は初期30秒のみpooled、E66は60〜900秒のB2048統計継承。E62は30秒以降の履歴導入、900秒で履歴を空にしてB8192へ切替。全条件が原初期化で、旧探索モデルのコードは持ち込んでいない。','','終端精度差+0.04pp以上を次seed確認候補とする規則を実行前固定した。候補は最終採択ではなく、seed0・利用済みvalidationのみ。CE悪化は併記し機械的拒否に使わない。STE98.10%は既存CE-bestの参考で選択規則が異なる。今回追加seed/testを自動実行していない。','','全使用engine/batch/radius/groupの事前監査、全checkpointの更新記録からの完全再構成、三値/固定scale、統計移行、S/G採否、work、CSV CE-best/終端、親監査モデルと凍結ソースSHA256を照合。初期準備/事前監査は時計外、途中graph/評価/保存は時計内。総費用は各summaryとPREFLIGHT.json参照。','','計画E132_LONG_PROTOCOL.md、一次結果tdt_mnist/results/e132-v60-20260924/。ソース・checkpoint・統計/RNG・全step・CSV・監査・ZIP/SHA256保存。']
 report=B/'doc/TDT-v6.0_E132_固定1時間長期比較.md';report.write_text('\n'.join(lines)+'\n');(R/'README.md').write_text('\n'.join(lines)+'\n')
 # Complete RUNNING before manifest so archive and live status agree.
 save('RUNNING.json',dict(status='complete',runs=5))
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.name not in ['archive_manifest.json','run.log'])+[report];manifest={str(p.relative_to(B)):sha(p) for p in files};save('archive_manifest.json',manifest);files.append(R/'archive_manifest.json');archive=B/'doc/TDT-v6.0_E132_実験データ.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(B))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n');print('E132 COMPLETE, all archive hashes verified',flush=True)
if __name__=='__main__':finish()
