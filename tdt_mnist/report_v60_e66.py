import json
import torch
from experiment_v59 import HERE,dump
r=HERE/'results/e66-v60-20260920'
modes=['b512_carry','b512_reset','b2048_carry','b2048_reset']
rows={m:json.loads((r/f'screen/{m}-s0/summary.json').read_text()) for m in modes}
ck=[torch.load(r/f'screen/{m}-s0/initial.pt',map_location='cpu',weights_only=False) for m in modes]
assert all(torch.equal(ck[0][k],c[k]) for c in ck[1:] for k in ['codes','scales'])
ref=rows['b512_carry']['best_validation']
eligible=[m for m in modes[1:] if rows[m]['best_validation']['accuracy']>=ref['accuracy']+.002-1e-12 and rows[m]['best_validation']['loss']<ref['loss']]
selected=min(eligible,key=lambda m:rows[m]['best_validation']['loss']) if eligible else None
lines=['# E66 バッチ拡大と統計リセットの交差比較','','E65 rms_reset seed0の30秒終端を共通親（原初期化から計60秒）として各30秒。推論条件はSTEと同じ。全座標有限差分感度のモーメント正規化、ReLU・三値重み、逆伝播なし。CE最小checkpointを選択し、親も含める。','','|条件|精度|CE|学習秒|準備秒|監査秒|試行数|','|---|---:|---:|---:|---:|---:|---:|']
for m,s in rows.items():
 v=s['best_validation'];lines.append(f"|{m}|{100*v['accuracy']:.2f}%|{v['loss']:.6f}|{s['loop_seconds']:.2f}|{s['preparation_seconds']:.2f}|{s['audit_seconds']:.2f}|{s['steps']}|")
lines+=['','候補：'+(selected or '追加条件未通過のためB512/carry維持')+'。最終採択なし。test0。親のcodes/scales完全一致を確認。引継ぎとリセットの実装は監査後に統計を復元/ゼロ化する。親学習60秒と準備・監査費用は別途必要。']
(HERE.parent/'doc/TDT-v6.0_E66_バッチ統計比較.md').write_text('\n'.join(lines)+'\n')
dump(r/'SEED0_STATUS.json',dict(status='complete',selected=selected,fallback='b512_carry',test_evaluations=0,adopted=False))
print(json.dumps(dict(selected=selected,results={m:s['best_validation'] for m,s in rows.items()})))
