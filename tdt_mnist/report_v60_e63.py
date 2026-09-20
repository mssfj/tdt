import json
import torch
from experiment_v59 import HERE,dump
r=HERE/'results/e63-v60-20260920'
modes=['control','priority','ema05','ema09']
rows={m:json.loads((r/f'screen/{m}-s0/summary.json').read_text()) for m in modes}
ck=[torch.load(r/f'screen/{m}-s0/initial.pt',map_location='cpu',weights_only=False) for m in modes]
assert all(torch.equal(ck[0][k],c[k]) for c in ck[1:] for k in ['codes','scales'])
parent=ck[0]['validation'];ref=rows['control']['best_validation']
assert abs(parent['accuracy']-.9724)<1e-12
eligible=[m for m in modes[1:] if rows[m]['best_validation']['accuracy']>=parent['accuracy']+.001-1e-12 and rows[m]['best_validation']['accuracy']>ref['accuracy'] and rows[m]['best_validation']['loss']<min(parent['loss'],ref['loss'])]
selected=min(eligible,key=lambda m:rows[m]['best_validation']['loss']) if eligible else None
lines=['# E63 高精度状態での評価蓄積診断','','v5.9直接辺の逆伝播なし親97.24%から各30秒。親学習16544.475秒は別途必要であり、原初期化からの高速学習の実証ではない。入力・モデル・ReLUはSTEと共通。全状態更新B8192、履歴を空から開始。CE最小checkpointに親も含める。','','|方式|精度|CE|学習秒|準備秒|監査秒|採択数|','|---|---:|---:|---:|---:|---:|---:|']
for m,s in rows.items():
 v=s['best_validation'];lines.append(f"|{m}|{v['accuracy']*100:.2f}%|{v['loss']:.6f}|{s['loop_seconds']:.2f}|{s['preparation_seconds']:.2f}|{s['audit_seconds']:.2f}|{s['accepted']}|")
lines+=['','追加seed短時間確認の対象：'+(selected or 'なし（事前条件未達）')+'。最終採択なし。test0。全条件で親codes/scales完全一致、数値監査通過。E62の途中状態での移行条件未達は変更しない。']
(HERE.parent/'doc/TDT-v6.0_E63_高精度状態比較.md').write_text('\n'.join(lines)+'\n')
dump(r/'SCREEN_FINISHED.json',dict(status='complete',selected=selected,adopted=False,test_evaluations=0))
print(json.dumps(dict(selected=selected,results={m:s['best_validation'] for m,s in rows.items()})))
