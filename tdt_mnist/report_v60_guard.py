"""Summarize E37a saved diagnostics without model/data access."""
import csv,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e37a-v60-20260920'
def main():
    s=json.loads((ROOT/'summary.json').read_text());done=json.loads((ROOT/'FINISHED.json').read_text())
    assert s['units']==done['units']==192 and s['comparisons']==1152
    groups=s['groups']
    with (ROOT/'by-seed-policy-batch.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
    all_rows=[r for r in groups if r['layer_group']=='all']
    lines=['# TDT-v6.0 E37a guard比較結果','','2026-09-20 UTC。192状態・層・反復条件、候補サイズとguard数の1152比較を完了。追加学習・test評価0回。','',
    'E35/E36のbest状態の候補を固定し、guardだけを入れ子のB128/B512/B1024へ変更した。全層k8、出力層のみk1、全層k1を比較。3seed・全16層・各4反復。diagnostic 512例はE35/E36と同じ利用済み集合であり、この追試は探索的。途中・停滞状態への一般化は未確認。','',
    '診断損失差は変更後−変更前、guard不採用は0。負が改善。効率は改善量合計÷（元の提案費用＋baselineと候補のguard費用）を100万layer-exampleあたりで表示。FLOPsや実学習速度ではない。','',
    '| 方策 | guard B | seed0 損失差 | seed1 損失差 | seed2 損失差 | 3seed平均 | 平均改善効率 |','|---|---:|---:|---:|---:|---:|---:|']
    for policy in ['all-k8','output-k1','all-k1']:
      for b in [128,512,1024]:
        rr=sorted([r for r in all_rows if r['policy']==policy and r['batch']==b],key=lambda r:r['seed'])
        d=[r['mean_guarded_diagnostic_delta'] for r in rr];eff=np.mean([r['improvement_per_million_layer_examples'] for r in rr])
        lines.append(f'| {policy} | {b} | {d[0]:+.7f} | {d[1]:+.7f} | {d[2]:+.7f} | {np.mean(d):+.7f} | {eff:+.6f} |')
    lines+=['','基準 all-k8/B128 に対し、各seedで損失差がより負、かつ改善効率がより大きい方策：','']
    passing=[]
    for policy in ['all-k8','output-k1','all-k1']:
      for b in [128,512,1024]:
        if policy=='all-k8' and b==128:continue
        checks=[]
        for seed in range(3):
            base=next(r for r in all_rows if r['seed']==seed and r['policy']=='all-k8' and r['batch']==128)
            cur=next(r for r in all_rows if r['seed']==seed and r['policy']==policy and r['batch']==b)
            checks.append(cur['mean_guarded_diagnostic_delta']<base['mean_guarded_diagnostic_delta'] and cur['improvement_per_million_layer_examples']>base['improvement_per_million_layer_examples'])
        if all(checks):passing.append(f'{policy}/B{b}')
    lines.append('、'.join(passing) if passing else '該当なし。')
    lines+=['','この比較はbest状態の探索的な指標であり、学習へ移行する正式な合格判定ではない。初期・途中の更新品質、validationによる学習比較、実時間費用の確認が残る。方向数・摂動半径・提案batchは固定しており、その影響は未測定。','',
    f"B128でE35/E36との採否不一致：{s['baseline128_acceptance_disagreements']}件。元モデル不変・三値制約・guardと提案batchの非重複を確認。E37aループ時間：{s['elapsed_seconds']:.2f}秒（データ準備等を除く）。候補を共有した診断の実時間を、各方策単独の学習時間とは扱わない。",'',
    '詳細：tdt_mnist/results/e37a-v60-20260920/summary.json、by-seed-policy-batch.csv、diagnostics/*.json、sources/。事前計画：tdt_mnist/E37_GUARD_PROTOCOL.md。']
    (HERE.parent/'doc/TDT-v6.0_E37a_guard比較.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
