"""Summarize E147 factorial effects and calibration cost without changing conditions."""
from pathlib import Path
import shutil
import numpy as np
import train_v60_e147 as e
r=e.R;assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed'];s=e.read(r/'summary.json');d=e.read(r/'decision_diagnostic.json');effects=[];aggregate=[]
for seed in range(3):
 rr={a['mode']:a for a in s['runs'] if a['seed']==seed};record=dict(seed=seed)
 for field in ['final_validation','alternate_validation','step16_validation','step32_validation']:
  if any(a.get(field) is None for a in rr.values()):record[field]=None;continue
  v={m:100*a[field]['accuracy'] for m,a in rr.items()};ce=v['ce_rebuild']-v['ce_carry'];sg=v['sigmoid_rebuild']-v['sigmoid_carry'];record[field]=dict(ce_rebuild_effect=ce,sigmoid_rebuild_effect=sg,interaction=sg-ce,objective_carry=v['sigmoid_carry']-v['ce_carry'],objective_rebuild=v['sigmoid_rebuild']-v['ce_rebuild'])
 effects.append(record)
means={}
for field in ['final_validation','alternate_validation','step16_validation','step32_validation']:
 means[field]=None if any(a[field] is None for a in effects) else {k:float(np.mean([a[field][k] for a in effects])) for k in effects[0][field]}
for mode in e.MODES:
 rr=[a for a in s['runs'] if a['mode']==mode];dd=[a for a in d['runs'] if a['mode']==mode];aggregate.append(dict(mode=mode,mean_calibration_seconds=float(np.mean([a['calibration_phase_seconds'] for a in rr])),mean_learning_seconds=float(np.mean([a['learning_phase_seconds'] for a in rr])),steps=sum(a['steps'] for a in rr),accepted=sum(a['accepted'] for a in dd),validation_improve=sum(a['validation_improve'] for a in dd),validation_equal=sum(a['validation_equal'] for a in dd),validation_worse=sum(a['validation_worse'] for a in dd),train_gain=sum(a['train_gain'][0] for a in dd),validation_gain=sum(a['validation_gain'][0] for a in dd)))
e.dump(r/'factorial_summary.json',dict(effects=effects,means=means,aggregate=aggregate,primary_includes_calibration=True));src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()})
lines=['','## 2×2比較の平均効果','','|指標|費用込み90秒pp|別形状90秒pp|固定16試行pp|固定32試行pp|','|---|---:|---:|---:|---:|']
labels=dict(ce_rebuild_effect='CEで統計再推定する効果',sigmoid_rebuild_effect='sigmoidで統計再推定する効果',interaction='再推定効果の差の差',objective_carry='carry時のsigmoid−CE',objective_rebuild='rebuild時のsigmoid−CE')
for k,label in labels.items():
 vals=['未到達' if means[field] is None else f"{means[field][k]:+.4f}" for field in ['final_validation','alternate_validation','step16_validation','step32_validation']];lines.append('|'+label+'|'+'|'.join(vals)+'|')
lines+=['','差の差は目的に特有の再推定効果を調べる記述値。主時間では再推定に時間を使うため、固定試行数の効果も合わせて読む。異なる候補が採択されるため学習軌跡も分岐する。','','|方式|再推定段階平均秒|学習段階平均秒|総試行|採択|採択の検証改善/同数/悪化|train正解差合計|検証正解差合計|','|---|---:|---:|---:|---:|---|---:|---:|']
for a in aggregate:lines.append(f"|{a['mode']}|{a['mean_calibration_seconds']:.2f}|{a['mean_learning_seconds']:.2f}|{a['steps']}|{a['accepted']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|{a['train_gain']:+d}|{a['validation_gain']:+d}|")
lines+=['','16 batchによる再推定は固定親の現在の感度を使う一方、旧統計が持っていた長い学習軌跡の履歴を失う。目的整合性・履歴長・推定分散を完全に独立には変えていないため、結果だけで不整合の存在や不存在を断定しない。既使用3親、短時間、検証5000例の比較。最終採用・追加長期実験なし。']
body='\n'.join(lines)+'\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E147_提案目的と統計再推定.md']:p.write_text(p.read_text()+body)
notes=[]
for a in s['comparisons']:
 diff='/'.join(f"{d['accuracy_pp']:+.3f}" for d in a['differences']);notes.append(f"{a['mode']} 対CE-carry {diff}pp、平均{a['mean_accuracy_pp']:+.4f}（別{a['mean_alternate_pp']:+.4f}）、確認基準{'通過' if a['confirmation_candidate'] else '未達'}。")
a=means['final_validation'];b=means['step32_validation'];fixed='未到達' if b is None else f"CE再推定{b['ce_rebuild_effect']:+.4f}/sigmoid再推定{b['sigmoid_rebuild_effect']:+.4f}/差の差{b['interaction']:+.4f}pp"
status='## 最新状態：E147 提案目的×統計再推定の2×2比較完了\n\n2026-09-26、4条件×3親各90秒（再推定費用込み）の12run完了。再推定は固定親16 batch×全16層のEMA再構成。\n\n'+'\n'.join(notes)+f"\n\n費用込み平均再推定効果はCE {a['ce_rebuild_effect']:+.4f}pp、sigmoid {a['sigmoid_rebuild_effect']:+.4f}pp、差の差{a['interaction']:+.4f}pp。固定32試行は{fixed}。目的整合性だけでなく履歴長/分散も変える比較で、原因の断定はしない。\n\n"
for a in aggregate:status+=f"{a['mode']}再推定段階平均{a['mean_calibration_seconds']:.2f}秒、採択{a['accepted']}、検証改善/同数/悪化{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}。\n"
status+='\nFINAL_STATUS complete、INTEGRITY_AUDIT passed、再推定全gradient CPU再構成/重み不変/同batch再生成/全checkpoint/EMA/目的式/候補/精度採否/終端/全選択train両形状/全採択検証両形状/望遠和/hash/ZIP通過。検証を再推定/採否不使用、test/diagnostic/最終採用/長期なし。完了結果を報告、再起動しない。次実験未登録。\n\n報告 doc/TDT-v6.0_E147_提案目的と統計再推定.md、一次 results/e147-v60-20260926/、factorial_summary.jsonに差の差・費用・集計。E137〜E147未コミット。\n\n'
p=Path('tdt_mnist/RESEARCH_STATUS_20260924.md');p.write_text(status+p.read_text());p=Path('doc/tdt-v6-paper/README.md');p.write_text(p.read_text()+'\nE147完了：CE/sigmoid×carry/rebuild各90秒（再推定費用込み）、3親12run。'+' '.join(notes)+' 全監査/ZIP通過。再推定は目的整合性に加え履歴長/分散も変える。検証採否/test/長期なし。[E147報告](../TDT-v6.0_E147_提案目的と統計再推定.md)。\n');e.archive()
