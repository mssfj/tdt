from pathlib import Path
import json,csv
import numpy as np
from experiment_v59 import HERE,dump
ROOT=HERE/'results/e44-v60-20260920';CONF=HERE/'results/e44b-v60-20260920'
def main():
    rows=[]
    for kind in ['relu','leaky01','leaky05','silu']:
        d=json.loads((ROOT/'screen'/kind/'summary.json').read_text());rows.append(dict(activation=kind,seed=0,accuracy=d['best_validation']['accuracy'],loss=d['best_validation']['loss'],final_accuracy=d['final_validation']['accuracy'],seconds=d['loop_seconds'],prep_seconds=d['preparation_seconds'],steps=d['steps']))
    for seed in [1,2]:
        for kind in ['relu','silu']:
            d=json.loads((CONF/'screen'/f'{kind}-s{seed}'/'summary.json').read_text());rows.append(dict(activation=kind,seed=seed,accuracy=d['best_validation']['accuracy'],loss=d['best_validation']['loss'],final_accuracy=d['final_validation']['accuracy'],seconds=d['loop_seconds'],prep_seconds=d['preparation_seconds'],steps=d['steps']))
    with (ROOT/'activation-comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    table='\n'.join(f"| {r['activation']} | {r['seed']} | {100*r['accuracy']:.2f}% | {r['loss']:.6f} | {100*r['final_accuracy']:.2f}% | {r['steps']} |" for r in rows)
    differences=[]
    for seed in range(3):
        vals={r['activation']:r['accuracy'] for r in rows if r['seed']==seed};differences.append(100*(vals['silu']-vals['relu']))
    summary=dict(rows=rows,silu_minus_relu_pp=differences,confirmation_mean_pp=float(np.mean(differences[1:])),adopted=False,test_evaluations=0);dump(ROOT/'summary.json',summary)
    report='''# E44/E44B 活性化関数比較

Leaky ReLUの傾き0.5を含め、ReLU、Leaky ReLU 0.1、Leaky ReLU 0.5、SiLUを比較した。全座標有限差分の提案方式を固定し、初期重み・データ列を揃え、各30秒で探索した。中間の7か所すべてに各活性化を適用。候補の採否とvalidationは通常FP32の該当モデルで評価する。

各活性化について初期・学習済み状態×全16層の数値監査、Graph/eager一致、三値隣接制約、ReLUの既存forwardとの完全一致を確認。更新の提案のみ丸め安定代理モデルを使用する。逆伝播・STE・連続潜在重みなし。

主指標は5秒間隔のvalidation CE最小checkpointの精度。終端精度は副指標。seed0のSiLU終端88.52%を主指標88.32%に差し替えない。

| 活性化 | seed | 主精度 | CE | 終端精度 | steps |
|---|---:|---:|---:|---:|---:|
'''+table+f'''

Leaky ReLU 0.5はseed0で88.18%、ReLU87.98%に対し+0.20ポイント。単一seedの探索結果であり、再現性・最終精度は未確認。

事前登録に従い最上位のSiLUのみ追加seed1/2でReLUと比較した。対応差はseed0/1/2で{differences[0]:+.2f}/{differences[1]:+.2f}/{differences[2]:+.2f}ポイント。確認用seed1/2平均{np.mean(differences[1:]):+.2f}ポイントで両方改善。探索seedと確認seedを区別して報告する。

SiLUは短時間の有望候補として保持。v5.9最強直接辺方式のvalidation97.3867%を短時間で超える採択条件は未達。活性化比較だけで採択しない。長時間の収束確認・test評価は行っていない。

経過時間にvalidationと保存を含み、準備時間は別記したCSVを参照。30秒比較はステップ数を揃えた比較ではなく、活性化の計算費用も含む。通常の実行時間変動は残る。全checkpointとソースはresults/e44-v60-20260920/およびe44b-v60-20260920/に保存。
'''
    (HERE.parent/'doc/TDT-v6.0_E44_活性化関数比較.md').write_text(report)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
