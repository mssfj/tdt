"""E146 outcome and matched first-proposal diagnostics; no new inference."""
from pathlib import Path
import shutil
import numpy as np
import torch
import train_v60_e146 as e
r=e.R;assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed'];s=e.read(r/'summary.json');d=e.read(r/'decision_diagnostic.json');aggregate=[];features=[]
for mode in e.MODES:
 rr=[x for x in d['runs'] if x['mode']==mode];aggregate.append(dict(mode=mode,**{k:sum(x[k] for x in rr) for k in ['selected','accepted','validation_improve','validation_equal','validation_worse']},train_gain=sum(x['train_gain'][0] for x in rr),validation_gain=sum(x['validation_gain'][0] for x in rr)))
for seed in range(3):
 root=r/f'runs/s{seed}';cp=torch.load(root/'ce/initial.pt',map_location='cpu',weights_only=False);base=cp['codes'][e.OFF[0]:e.OFF[1]].numpy()
 with np.load(root/'ce/gradients.npz') as a:g0=a['g1'].astype(float);q0=a['q1'].copy()
 z0=e.numpy_targets(base,q0,'ce',1);ix0=set(np.flatnonzero(z0[-1]!=base).tolist())
 for mode in e.MODES[1:]:
  initial=torch.load(root/mode/'initial.pt',map_location='cpu',weights_only=False);assert torch.equal(cp['codes'],initial['codes']) and torch.equal(cp['scales'],initial['scales'])
  for a,b in zip(cp['evidence'],initial['evidence']):assert a['t']==b['t'] and torch.equal(a['first'],b['first']) and torch.equal(a['second'],b['second'])
  assert e.read(root/'ce/config.json')['data_seed']==e.read(root/mode/'config.json')['data_seed']
  with np.load(root/mode/'gradients.npz') as a:g=a['g1'].astype(float);q=a['q1'].copy()
  zz=e.numpy_targets(base,q,mode,1);ix=set(np.flatnonzero(zz[-1]!=base).tolist());den=np.linalg.norm(g)*np.linalg.norm(g0)
  features.append(dict(seed=seed,mode=mode,first_step_changed_candidates=sum(not np.array_equal(a,b) for a,b in zip(z0[1:],zz[1:])),max32_index_jaccard=len(ix&ix0)/len(ix|ix0) if ix|ix0 else 1.,raw_gradient_norm_ratio=float(np.linalg.norm(g)/np.linalg.norm(g0)) if np.linalg.norm(g0) else None,raw_gradient_cosine=float(np.dot(g,g0)/den) if den else None))
e.dump(r/'descriptive_summary.json',dict(aggregate=aggregate,matched_first_step_proposals=features))
lines=['','## 結果の集計','','|提案目的|seed0/1/2の対CE差pp|平均差pp|別形状平均差pp|固定16/32試行差pp|親比平均pp|確認基準|','|---|---|---:|---:|---|---:|---|']
notes=[]
for a in s['comparisons']:
 ds=a['differences'];fixed=[float(np.mean([x[k] for x in ds])) for k in ['step16_pp','step32_pp']];parent=float(np.mean([x['parent_pp'] for x in ds]));result='通過' if a['confirmation_candidate'] else '未達';dif='/'.join(f"{x['accuracy_pp']:+.3f}" for x in ds);lines.append(f"|{a['mode']}|{dif}|{a['mean_accuracy_pp']:+.4f}|{a['mean_alternate_pp']:+.4f}|{fixed[0]:+.4f}/{fixed[1]:+.4f}|{parent:+.4f}|{result}|");notes.append(f"{a['mode']} 対CE {dif}pp、平均{a['mean_accuracy_pp']:+.4f}（別{a['mean_alternate_pp']:+.4f}）、基準{result}。")
lines+=['','|提案目的|選択非stay|採択|採択の検証改善/同数/悪化|train正解差合計|検証正解差合計|','|---|---:|---:|---|---:|---:|']
for a in aggregate:lines.append(f"|{a['mode']}|{a['selected']}|{a['accepted']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|{a['train_gain']:+d}|{a['validation_gain']:+d}|")
lines+=['','## 同一初期状態で候補生成が変わったか','','同じ親・同じ初回P batch・同じEMA/tからのlayer0初回提案を保存gradient/scoreで再構成する追加記述。候補数はstayを除く6個。最大32候補のJaccardは変更するindex集合の一致度であり、変更方向の一致度ではない。','','|seed|目的|CEから異なる候補数/6|最大32のindex Jaccard|感度norm比|感度cos類似度|','|---:|---|---:|---:|---:|---:|']
for a in features:
 f=lambda x:'未定義' if x is None else f'{x:.4f}';lines.append(f"|{a['seed']}|{a['mode']}|{a['first_step_changed_candidates']}/6|{a['max32_index_jaccard']:.4f}|{f(a['raw_gradient_norm_ratio'])}|{f(a['raw_gradient_cosine'])}|")
lines+=['','感度の尺度差も目的変更の一部であり、親のCE統計を引き継いだ混合履歴への影響を含む。独立した目的専用統計や原初期化からの学習の優劣は結論しない。方式間で軌跡が分岐するため、採択悪化率差だけを生成法の因果効果としない。基準通過があっても短期確認候補であり最終採用ではない。']
body='\n'.join(lines)+'\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E146_提案感度の目的関数比較.md']:p.write_text(p.read_text()+body)
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()})
status='## 最新状態：E146 候補生成の目的関数比較完了\n\n2026-09-26、元親3seed×CE/softplus/sigmoid各60秒の9run完了。生成目的だけ変更、S8192精度選択・全train精度guard共通、統計carry。\n\n'+'\n'.join(notes)+'\n\n'
for a in aggregate:status+=f"{a['mode']}採択{a['accepted']}、検証改善/同数/悪化{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}、train正解差合計{a['train_gain']:+d}/検証{a['validation_gain']:+d}。\n"
status+='\n同一初回P/親/EMAから候補差と感度norm/cosを保存記録で確認。CE由来統計を引き継ぐ短期切替なので目的専用統計/原初期化の比較ではない。FINAL_STATUS complete、INTEGRITY_AUDIT passed、CE旧engine全層一致/NumPy目的式/全checkpoint/EMA/候補/採否/全選択train両形状/全採択検証両形状/望遠和/hash/ZIP通過。test/diagnostic/最終採用/長期開始なし。完了結果を報告、再起動しない。次実験未登録。\n\n報告 doc/TDT-v6.0_E146_提案感度の目的関数比較.md、一次 results/e146-v60-20260926/。E137〜E146未コミット。\n\n'
p=Path('tdt_mnist/RESEARCH_STATUS_20260924.md');p.write_text(status+p.read_text());p=Path('doc/tdt-v6-paper/README.md');p.write_text(p.read_text()+'\nE146完了：候補生成目的だけ変更、精度選択/採否共通。'+' '.join(notes)+' 統計carryの後半切替比較。全監査/ZIP通過、test/最終採用/長期なし。[E146報告](../TDT-v6.0_E146_提案感度の目的関数比較.md)。\n');e.archive()
