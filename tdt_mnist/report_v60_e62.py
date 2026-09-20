import json
from pathlib import Path
from experiment_v59 import HERE,dump
ROOT=HERE/'results/e62-v60-20260920'
def main():
    modes=['control','priority','ema05']
    rows={m:json.loads((ROOT/f'screen/{m}-s0/summary.json').read_text()) for m in modes}
    ref=rows['control']['best_validation']
    eligible=[m for m in ['ema05'] if rows[m]['best_validation']['accuracy']>=ref['accuracy']+.003-1e-12 and rows[m]['best_validation']['loss']<ref['loss']]
    selected=min(eligible,key=lambda m:rows[m]['best_validation']['loss']) if eligible else None
    lines=['# E62 学習途中の辺評価蓄積比較','','MNIST9x10・99954三値重み・16層・ReLU・A8・固定scaleを共通とし、共通のE61 control seed0の30秒終端からB2048で各30秒追加。逆伝播/STE/潜在連続重みなし。validation CE最小checkpointを選択。','','|方式|精度|CE|学習秒|準備秒|監査秒|試行数|採択数|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,s in rows.items():
        v=s['best_validation'];lines.append(f"|{m}|{v['accuracy']*100:.2f}%|{v['loss']:.6f}|{s['loop_seconds']:.2f}|{s['preparation_seconds']:.2f}|{s['audit_seconds']:.2f}|{s['steps']}|{s['accepted']}|")
    lines+=['','controlはランダム64座標、priorityは履歴上位32＋ランダム32を新しい評価で順位付け、ema05は同じ優先抽出と現在三値状態に対応するCE差の移動平均。段階開始時に履歴を空にするため、初回は全64座標ランダム。親学習30秒を別途必要とする。選択と独立guardは現在の通常FP32損失を使用。','', '事前条件を通過した追加短時間確認候補：'+(selected or 'なし')+'。STE最終精度超えや改善学習則の採択は未達。test評価0。']
    (HERE.parent/'doc/TDT-v6.0_E62_途中状態比較.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'SEED0_STATUS.json',dict(status='complete',selected=selected,test_evaluations=0,adopted=False))
    print(json.dumps(dict(selected=selected,results={m:s['best_validation'] for m,s in rows.items()})))
if __name__=='__main__':main()
