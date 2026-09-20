"""E42 screen summary; no candidate adopted by a short screen."""
import json,csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE/'results/e42-v60-20260920'
def main():
    assert (ROOT/'FINISHED.json').exists();rows=[]
    for seed in range(3):
        for method in ['baseline','ce','error','margin']:
            s=json.loads((ROOT/'trajectories'/f'{method}-s{seed}'/'summary.json').read_text())
            rows.append(dict(seed=seed,method=method,accuracy=100*s['best_validation']['accuracy'],loss=s['best_validation']['loss'],final_accuracy=100*s['final_validation']['accuracy'],seconds=s['loop_seconds'],steps=s['steps']))
    groups=[]
    for method in ['ce','error','margin']:
        paired=[]
        for seed in range(3):
            b=next(r for r in rows if r['seed']==seed and r['method']=='baseline');v=next(r for r in rows if r['seed']==seed and r['method']==method);paired.append(v['accuracy']-b['accuracy'])
        groups.append(dict(method=method,mean_delta_pp=float(np.mean(paired)),paired_deltas=paired,screen_pass=bool(np.mean(paired)>=.15 and min(paired)>=-.30)))
    (ROOT/'summary.json').write_text(json.dumps(dict(rows=rows,comparisons=groups,adopted=False,reason='short discovery only; direct-edge target not met',test_evaluations=0),indent=2)+'\n')
    with (ROOT/'results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# E42 分類指標による候補選択の短時間比較','','各60秒、同じ三値モデル・初期seed0/1/2。CE最小checkpointのvalidation精度。公式test・diagnostic評価0回。','', '| 方式 | seed0精度 % | seed1 | seed2 | 平均 % |','|---|---:|---:|---:|---:|']
    for m in ['baseline','ce','error','margin']:
        rr=[r['accuracy'] for r in rows if r['method']==m];lines.append(f'| {m} | {rr[0]:.2f} | {rr[1]:.2f} | {rr[2]:.2f} | {np.mean(rr):.4f} |')
    lines+=['','baselineは固定k8、ceは候補と独立確認をCEで判定、errorは分類誤り数優先で同数ならCE、marginは最有力誤答と正解の得点差のsoftplusで判定。候補提案は同じ。','', 'これは予備探索であり採択ではない。v5.9最良直接辺拡張のvalidation97.3867%・所要時間16543.3秒/seedを上回る必要がある。ユーザーの短時間探索指示により、この系列の120秒延長は行わない。','', '詳細：tdt_mnist/results/e42-v60-20260920/summary.json、results.csv、trajectories/。']
    (HERE.parent/'doc/TDT-v6.0_E42_分類指標比較.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
