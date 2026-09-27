"""Recover E142 aggregation after empty rejected-group boolean-mask bug.
Preserves original frozen sources and FAILURE.json. No candidate re-selection.
"""
import os,time,shutil
from pathlib import Path
import numpy as np
import torch
import diagnose_v60_e142 as e
from experiment_v59 import setup,datasets,dump
from diagnose_v60_e127 import Evaluator,stats
@torch.no_grad()
def main():
 r=e.R;assert (r/'FAILURE.json').exists() and not (r/'FINAL_STATUS.json').exists()
 src=r/'recovery_sources';src.mkdir(exist_ok=False)
 for p in [Path(__file__),Path(e.__file__)]:shutil.copy2(p,src/p.name)
 dump(r/'recovery_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()});dump(r/'RECOVERY.json',dict(reason='Empty rejected group produced float rather than bool index array.',fix='Explicit dtype=bool for bin mask.',original_failure_preserved=True,original_sources_preserved=True,measurements_reused=True,protocol_unchanged=True))
 assert e.aggregate([])['n']==0 and e.aggregate([])['pearson'] is None
 setup(0);start=time.perf_counter();data=datasets();trainy=data[0][1].cpu().numpy();valy=data[1][1].cpu().numpy();assert np.array_equal(trainy,np.load(r/'inputs/train_labels.npy'));assert np.array_equal(valy,np.load(r/'validation_labels.npy'));ev={b:Evaluator(b) for b in [256,8192]};independent=[]
 selected=e.read(r/'selected_candidates.json');panel=e.read(r/'first16_candidates.json');endpoints=e.read(r/'endpoints.json');assert len(selected)==414 and len(panel)==864 and len(endpoints)==9
 for endpoint in endpoints:
  seed,mode=endpoint['seed'],endpoint['mode'];root=r/'inputs'/f'runs/s{seed}/{mode}';parent=torch.load(r/'inputs/inputs'/f's{seed}.pt',map_location='cpu',weights_only=False);c=parent['codes'].clone();steps=[e.json.loads(t) for t in (root/'steps.jsonl').read_text().splitlines()];rows=[a for a in selected if a['seed']==seed and a['mode']==mode];by_step={a['step']:a for a in rows}
  for step in steps:
   cc=c.clone();cc[step['indices']]=torch.tensor(step['values'],dtype=torch.int8)
   if step['indices']:
    a=by_step[step['step']];assert step['accepted']==a['accepted']
    for ident,code in [(a['before'],c),(a['after'],cc)]:
     with np.load(r/'evaluations'/f'{ident}.npz') as f:assert np.array_equal(f['codes'],code.numpy()) and np.array_equal(f['scales'],parent['scales'].numpy())
   if step['accepted']:c=cc
  last=torch.load(root/'last.pt',map_location='cpu',weights_only=False);assert torch.equal(last['codes'],c)
  with np.load(r/'evaluations'/f"{endpoint['after']}.npz") as a:assert stats(a['losses'][0],a['predictions'][0],valy)==last['validation']
  for split in ['train','validation']:
   for b in ['256','8192']:assert sum(a[split][b]['correct_gain'] for a in rows if a['accepted'])==endpoint[split][b]['correct_gain']
  first=rows[0]
  for ident in [first['before'],first['after']]:
   with np.load(r/'evaluations'/f'{ident}.npz') as a:
    cc=torch.from_numpy(a['codes'].copy());s=torch.from_numpy(a['scales'].copy()).cuda();key=e.codekey(cc)
    with np.load(root/'train_evaluations'/f'{key}.npz') as tr:
     for i,b in enumerate([256,8192]):
      _,p=ev[b].full(cc.cuda(),s,*data[0]);assert np.array_equal(p,tr['predictions'][i]);loss,p=ev[b].full(cc.cuda(),s,*data[1]);assert np.array_equal(p,a['predictions'][i]) and np.array_equal(loss,a['losses'][i])
  independent.append(dict(seed=seed,mode=mode,first_selected_step=first['step'],train_and_validation_both_shapes=True));dump(r/'RUNNING.json',dict(status='recovery_audit',done=len(independent),total=9,pid=os.getpid()))
 groups=e.summaries(selected,panel);dump(r/'summary.json',dict(groups=groups,endpoints=endpoints,selected_count=414,panel_count=864,validation_states=len(list((r/'evaluations').glob('*.npz'))),recovery_seconds=time.perf_counter()-start,test_evaluations=0,new_training=False,adopted=False))
 e.audit(selected,panel,trainy,valy)
 for name,h in e.read(r/'recovery_source_hashes.json').items():assert e.sha(src/name)==h
 dump(r/'INTEGRITY_AUDIT.json',dict(passed=True,source_input_hashes=True,recovery_source_hashes=True,saved_predictions_reduction=True,selected_count=414,primary_count=54,panel_count=864,all_trajectories_and_endpoints=True,accepted_deltas_telescope=True,independent_remeasurement=independent,validation_endpoints_match=True,graph_eager_first_chunk=True,original_failure_preserved=True))
 e.export_csv(selected,panel);e.plot(selected,groups);e.report(groups,endpoints,len(panel))
 for p in [e.REPORT,r/'README.md']:p.write_text(p.read_text()+'\n集計復旧記録：初回は空の棄却群のbin抽出でindex型エラー。候補測定は全件完了済み。bool型指定のみ修正し保存配列から集計、全監査と各run初回候補のtrain/validation両形状再測定を実施。元の凍結ソースとFAILURE.jsonは保存、修正はrecovery_sources/RECOVERY.jsonに別記録。条件や対象は変更していない。\n')
 dump(r/'FINAL_STATUS.json',dict(status='complete',selected=414,primary=54,panel=864,test_evaluations=0,new_training=False,adopted=False,aggregation_recovered=True));dump(r/'RUNNING.json',dict(status='complete'));e.archive();print('E142 COMPLETE, recovered aggregation, archive verified',flush=True)
if __name__=='__main__':main()
