import json
from pathlib import Path
from experiment_v59 import HERE,dump
ROOT=HERE/'results/e65-v60-20260920'
def main():
    modes=['direct','rms_reset','rms_carry']
    rows={m:json.loads((ROOT/f'screen/{m}-s0/summary.json').read_text()) for m in modes}
    ref=rows['direct']['best_validation']
    eligible=[m for m in ['rms_reset','rms_carry'] if rows[m]['best_validation']['accuracy']>=ref['accuracy']+.003-1e-12 and rows[m]['best_validation']['loss']<ref['loss']]
    selected=min(eligible,key=lambda m:rows[m]['best_validation']['loss']) if eligible else None
    lines=['# E65 途中状態における感度蓄積比較','','MNIST9x10・99954三値重み・16層・ReLU・A8・固定scaleを共通とし、E64 rms seed0の30秒終端を共通親としてB512で各30秒追加。逆伝播/STE/潜在連続重みなし。validation CE最小checkpointを選択。','','|方式|精度|CE|学習秒|準備秒|監査秒|試行数|採択数|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,s in rows.items():
        v=s['best_validation'];lines.append(f"|{m}|{v['accuracy']*100:.2f}%|{v['loss']:.6f}|{s['loop_seconds']:.2f}|{s['preparation_seconds']:.2f}|{s['audit_seconds']:.2f}|{s['steps']}|{s['accepted']}|")
    lines+=['','directは履歴なし直接辺64。rms_resetは感度正規化統計を空から開始し、rms_carryは親の一次・二次モーメントと時刻を復元する。親学習30秒は無料扱いしない。選択と独立guardは通常FP32。','', '事前条件を通過した追加短時間確認候補：'+(selected or 'なし')+'。STE最終精度超えや改善学習則の採択は未達。test評価0。']
    (HERE.parent/'doc/TDT-v6.0_E65_途中感度比較.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'SEED0_STATUS.json',dict(status='complete',selected=selected,test_evaluations=0,adopted=False))
    print(json.dumps(dict(selected=selected,results={m:s['best_validation'] for m,s in rows.items()})))
if __name__=='__main__':main()
