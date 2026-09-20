import json,hashlib
from pathlib import Path
import torch
from experiment_v59 import HERE,dump
r=HERE/'results/e66-v60-20260920'
rows=[]
for seed in range(3):
 pair=[];ck=[]
 for mode in ['b512_carry','b2048_carry']:
  s=json.loads((r/f'screen/{mode}-s{seed}/summary.json').read_text());pair.append(s)
  ck.append(torch.load(r/f'screen/{mode}-s{seed}/initial.pt',map_location='cpu',weights_only=False))
 assert all(torch.equal(ck[0][k],ck[1][k]) for k in ['codes','scales'])
 a,b=[s['best_validation'] for s in pair]
 rows.append(dict(seed=seed,control_accuracy=a['accuracy'],candidate_accuracy=b['accuracy'],control_ce=a['loss'],candidate_ce=b['loss'],delta_pp=100*(b['accuracy']-a['accuracy']),passed=b['accuracy']>a['accuracy'] and b['loss']<a['loss']))
passed=all(row['passed'] for row in rows)
dump(r/'REPLICATION_STATUS.json',dict(status='complete',rows=rows,passed=passed,adopted=False,test_evaluations=0))
p=HERE.parent/'doc/TDT-v6.0_E66_バッチ統計比較.md';text=p.read_text().split('\n## 追加seed')[0]
text+='\n## 追加seed\n\n|seed|対照精度|B2048引継ぎ精度|差（ポイント）|CE差|\n|---|---:|---:|---:|---:|\n'
for row in rows:text+=f"|{row['seed']}|{100*row['control_accuracy']:.2f}%|{100*row['candidate_accuracy']:.2f}%|{row['delta_pp']:+.2f}|{row['candidate_ce']-row['control_ce']:+.6f}|\n"
text+='\n追加seedの精度・CE双方の改善条件：'+('通過。次の短時間段階比較へ進めるが、最終採択は未達。' if passed else '未達。長時間確認へ進めない。')+'\n全seedで対応する初期codes/scalesの完全一致を検証。test0。\n'
p.write_text(text)
dump(r/'sources_sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((r/'sources').iterdir()) if p.is_file()})
print(json.dumps(dict(rows=rows,passed=passed)))
