"""Report preregistered resolution screen without changing checkpoint selection."""
import json
from pathlib import Path
import torch
from experiment_v59 import HERE,dump
ROOT=HERE/'results/e60-v60-20260920'
def main():
    rows={n:json.loads((ROOT/f'screen/{n}-s0/summary.json').read_text()) for n in ['native','low784','mid784','high784']}
    ck=[torch.load(ROOT/f'screen/{n}-s0/initial.pt',map_location='cpu',weights_only=False) for n in ['low784','mid784','high784']]
    assert all(torch.equal(ck[0][k],c[k]) for c in ck[1:] for k in ['codes','scales'])
    low=rows['low784']['best_validation']
    eligible=[n for n in ['mid784','high784'] if rows[n]['best_validation']['accuracy']>=low['accuracy']+.003-1e-12 and rows[n]['best_validation']['loss']<low['loss']]
    selected=min(eligible,key=lambda n:rows[n]['best_validation']['loss']) if eligible else None
    result=dict(status='seed0_complete',selected_for_extra_short_seeds=selected,matched_initial_codes_and_scales=True,test_evaluations=0,adopted=False)
    lines=['# E60 解像度の短時間比較','','同じ学習則（SiLU・隣接直接辺64・独立guard）を原初期化から各30秒。CE最小checkpointを選択。三値重み、逆伝播・STEなし。','','|入力条件|重み数|validation精度|CE|学習秒|準備秒|監査秒|データ秒|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,s in rows.items():
        v=s['best_validation'];lines.append(f"|{n}|{s['config']['n_weights']}|{v['accuracy']*100:.2f}%|{v['loss']:.6f}|{s['loop_seconds']:.2f}|{s['preparation_seconds']:.2f}|{s['audit_seconds']:.2f}|{s['data_seconds']:.2f}|")
    lines+=['','low784/mid784/high784の初期重み・スケールが完全一致することをcheckpointで確認。全条件の数値監査を通過。',f'','追加seed短時間確認の対象：'+(selected if selected else 'なし（事前条件未達）')+'。長時間確認・最終採択には進んでいない。test評価0。','','nativeは9×10を90入力に、残りはそれぞれ9×10/14×14/28×28を784入力に渡す。低解像度はnearest拡大であり情報を復元しない。後3条件間の差は容量一定での入力情報・表現の差。nativeとの差には入力層容量と初期化も含む。学習則の変更効果は本実験では測定していない。30秒での初期学習効率であり、収束精度や99%到達の可否を示す結果ではない。']
    (HERE.parent/'doc/TDT-v6.0_E60_解像度比較.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'SEED0_STATUS.json',result);print(json.dumps(result))
if __name__=='__main__':main()
