"""Report saved E35/E36 data, without GPU or dataset access."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e35-e36-v60-20260920'
def main():
    finished=json.loads((ROOT/'FINISHED.json').read_text())
    rows=[json.loads(p.read_text()) for p in sorted((ROOT/'diagnostics').glob('*.json'))]
    assert finished['units']==len(rows)==384
    assert len({(r['seed'],r['stage'],r['layer'],r['repeat']) for r in rows})==384
    table=[]
    for stage in ['initial','best']:
      for seed in range(3):
       for group,layers in [('all',range(16)),('hidden',range(15)),('output',[15])]:
        rr=[r for r in rows if r['stage']==stage and r['seed']==seed and r['layer'] in layers]
        singles=[v for r in rr for v in r['single_deltas']]
        item=dict(stage=stage,seed=seed,layer_group=group,units=len(rr),sign_correct=float(np.mean([v[0]<0 for v in singles])),interference_diagnostic=float(np.mean([r['interference'][2] for r in rr])))
        for k in ['k1','k8']:
            ds=[r[k+'_delta'] for r in rr];accepted=[v for v in ds if v[1]<0]
            item[k+'_guarded']=float(np.mean([v[2] if v[1]<0 else 0 for v in ds]))
            item[k+'_acceptance']=len(accepted)/len(ds)
            item[k+'_false_improvement']=float(np.mean([v[2]>=0 for v in accepted])) if accepted else None
        table.append(item)
    with (ROOT/'by-state-seed-layer.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines=['# TDT-v6.0 E35・E36 再開診断結果','', '2026-09-20 UTC。384条件完了。追加学習・公式test評価は0回。', '',
    '目的：三値重み・逆伝播なし学習の精度・計算費を改善するため、E34提案法の変更予測の誤差と複数変更の干渉を切り分ける。', '',
    '配布ZIPからE34のbestモデルとsummaryを復元した。30/120/600秒のcheckpointはないため、初期状態とvalidation損失で選んだbest状態のみを対象とした。bestを停滞状態と断定しない。3seed、全16層、各4反復。反復を独立seedとして数えない。', '',
    '提案B128・16方向・半径0.05。別train B128でguardし、共通のdiagnostic 512例で評価。diagnosticには利用歴があり、新しい未使用集合ではない。候補採否には使わない。', '',
    '値は交差エントロピーの変更後−変更前。負が改善。guard不採用は0として集計。予測符号一致率は選ばれた単独変更が提案batchで実際に改善した割合であり、全座標の予測精度ではない。', '',
    '| 状態 | seed | 単独変更の符号一致率 | k1 guard後の診断損失差 | k8 guard後の診断損失差 |', '|---|---:|---:|---:|---:|']
    for r in table:
        if r['layer_group']=='all':lines.append(f"| {r['stage']} | {r['seed']} | {r['sign_correct']:.2%} | {r['k1_guarded']:+.7f} | {r['k8_guarded']:+.7f} |")
    lines+=['','層群別の値：','','| 状態 | 層群 | k1 guard後（3seed平均） | k8 guard後（3seed平均） | 集合−単独和の診断損失差 |','|---|---|---:|---:|---:|']
    for stage in ['initial','best']:
      for group in ['hidden','output']:
        rr=[r for r in table if r['stage']==stage and r['layer_group']==group]
        means=[np.mean([r[k] for r in rr]) for k in ['k1_guarded','k8_guarded','interference_diagnostic']]
        lines.append(f'| {stage} | {group} | {means[0]:+.7f} | {means[1]:+.7f} | {means[2]:+.7f} |')
    lines+=['','解釈・次段階：','', '選ばれた単独変更の提案batch上の改善率は初期97〜99%からbest81〜87%へ低下した。bestではk8のguard後診断損失差がseed0/1で微増、seed2で改善した。k1は3seedとも平均改善したが、k1への全面置換による学習改善を示すものではない。', '', 'bestの出力層ではk8のguard後診断損失差が3seed平均+0.0018173、集合変更と単独変更の和との差が+0.0028366だった。出力層の変更数制限とguard batch拡大をE37の優先候補とする。隠れ層ではk8が平均改善しており、層を区別する。これらは探索的解釈で、原因の確定ではない。', '', '初期とbestは別集計とし、合算で継続学習の優位を判断しない。k1/k8の比較は同じ提案に基づく局所診断であり、学習精度・収束やC8に対する優位の証明ではない。層別の結果からE37の方向数・半径・guard batch比較を設計する。途中・停滞checkpointの欠損により、元のE35時点別計画は未完了。', '',
    '検証：復元bestのvalidation損失一致、全16層のsuffix再構成一致、候補の隣接三値制約、元モデル不変を確認。費用は各条件JSONに提案秒・総秒・layer-example数を保存。総FLOPsではなく、validation監査等の費用は各条件外。', '',
    '詳細：tdt_mnist/results/e35-e36-v60-20260920/ の summary.json、audit.json、by-state-seed-layer.csv、diagnostics/*.json。計画：tdt_mnist/E35_E36_PROTOCOL.md。']
    (HERE.parent/'doc/TDT-v6.0_E35-E36_再開診断.md').write_text('\n'.join(lines)+'\n')
    hashes={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'activation_quantization.py',HERE/'residual_followup_models.py',Path(__file__)]}
    (ROOT/'dependency-hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
