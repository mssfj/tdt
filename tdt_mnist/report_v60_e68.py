import json
import torch
from experiment_v59 import HERE,dump
r=HERE/'results/e68-v60-20260920'
modes=['b512_r005','b512_r001','b8192_r005','b8192_r001']
rows={m:json.loads((r/f'screen/{m}-s0/summary.json').read_text()) for m in modes}
cks=[torch.load(r/f'screen/{m}-s0/initial.pt',map_location='cpu',weights_only=False) for m in modes]
assert all(torch.equal(cks[0][k],c[k]) for c in cks[1:] for k in ['codes','scales'])
parent=cks[0]['validation'];ref=rows['b512_r005']['best_validation']
eligible=[m for m in modes[1:] if rows[m]['best_validation']['accuracy']>=parent['accuracy']+.001-1e-12 and rows[m]['best_validation']['accuracy']>ref['accuracy'] and rows[m]['best_validation']['loss']<min(parent['loss'],ref['loss'])]
selected=min(eligible,key=lambda m:rows[m]['best_validation']['loss']) if eligible else None
lines=['# E68 収束付近の半径・バッチ診断','','E67R2 best97.04%を共通親として各30秒。親学習1380.653秒と準備費用を別途必要とする。全条件モーメントをリセット。CE最小checkpointには親も含む。原初期化からの最終精度の実証ではない。','','|条件|精度|CE|学習秒|準備秒|監査秒|採択数|','|---|---:|---:|---:|---:|---:|---:|']
for m,s in rows.items():
 v=s['best_validation'];lines.append(f"|{m}|{100*v['accuracy']:.2f}%|{v['loss']:.6f}|{s['loop_seconds']:.2f}|{s['preparation_seconds']:.2f}|{s['audit_seconds']:.2f}|{s['accepted']}|")
lines+=['','事前条件を満たした追加短時間確認候補：'+(selected or 'なし')+'。STE最終精度超え/採択未達、test0。全条件の親codes/scales一致と数値監査通過を確認。']
(HERE.parent/'doc/TDT-v6.0_E68_半径バッチ比較.md').write_text('\n'.join(lines)+'\n')
dump(r/'SCREEN_FINISHED.json',dict(status='complete',selected=selected,adopted=False,test_evaluations=0))
print(json.dumps(dict(selected=selected,results={m:s['best_validation'] for m,s in rows.items()})))
