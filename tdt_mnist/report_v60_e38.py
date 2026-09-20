"""Report E38 saved state and paired diagnostics, no model/data access."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e38-v60-20260920'
def main():
    finished=json.loads((ROOT/'FINISHED.json').read_text())
    summary=json.loads((ROOT/'summary.json').read_text())
    rows=[json.loads(p.read_text()) for p in (ROOT/'diagnostics').glob('*.json')]
    assert finished['units']==summary['units']==len(rows)==288
    assert len({(r['seed'],str(r['stage']),r['repeat']) for r in rows})==288
    assert len(list((ROOT/'audits').glob('*.json')))==9
    for r in rows:
        assert len(r['comparisons'])==4 and r['diagnostic_examples']==5000
        assert not set(r['proposal_indices']) & set(r['guard_indices'])
        assert set(r['changes'][0]['indices']).issubset(r['changes'][1]['indices'])
    groups=summary['groups']
    for group in groups:
        rr=[r for r in rows if r['seed']==group['seed'] and r['stage']==group['stage']]
        for k in [1,8]:
            vv=[next(v for v in r['comparisons'] if v['k']==k and v['batch']==group['batch']) for r in rr]
            accepted=[v for v in vv if v['accepted']]
            group[f'k{k}_harmful']=float(np.mean([max(0,v['guarded_delta']) for v in vv]))
            group[f'k{k}_false_improvement']=float(np.mean([v['diagnostic_delta']>=0 for v in accepted])) if accepted else None
            group[f'k{k}_improvement_per_million_layer_examples']=-sum(v['guarded_delta'] for v in vv)/sum(v['selection_layer_examples'] for v in vv)*1e6
    with (ROOT/'by-stage-seed-guard.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
    lines=['# TDT-v6.0 E38：初期・途中状態の出力層k1確認','','2026-09-20 UTC。全層k8の状態取得3run（各120秒）、初期・30秒・120秒の288診断条件／1152比較を完了。公式test評価0回。','',
    '同じ状態・同じ候補順位で出力層のk1とk8を比較した。両方策の隠れ層は同一なので、異なる出力層だけを測った。出力層k1方策そのものを継続学習した結果ではない。途中状態は新しいE38の基準方式から取得し、失われたE34 checkpointの復元とは扱わない。','',
    '各状態・seedで32反復。提案B128、16方向、半径0.05。guard B128を主比較、B512を副比較とし、diagnostic全5000例で評価した。diagnosticは以前にも利用されている集合で、新しい未使用評価集合ではない。反復・共通評価例を独立学習seedとして数えない。','',
    '損失差は変更後−変更前。guard不採用は0。k1−k8が負ならk1が有利、正ならk8が有利。同じguard数では計上した提案・guard費用は等しい。','',
    '| 状態 | guard B | k1損失差（3seed平均） | k8損失差（3seed平均） | k1−k8（seed0） | seed1 | seed2 |','|---|---:|---:|---:|---:|---:|---:|']
    decisions={}
    for stage in ['initial',30,120]:
      for b in [128,512]:
        rr=sorted([r for r in groups if r['stage']==stage and r['batch']==b],key=lambda r:r['seed'])
        mean1=np.mean([r['k1_mean'] for r in rr]);mean8=np.mean([r['k8_mean'] for r in rr]);d=[r['paired_k1_minus_k8'] for r in rr]
        lines.append(f'| {stage} | {b} | {mean1:+.7f} | {mean8:+.7f} | {d[0]:+.7f} | {d[1]:+.7f} | {d[2]:+.7f} |')
        if b==128:
            decisions[str(stage)]={'k1_favorable_seeds':sum(x<0 for x in d),'paired_differences':d,'all_seed_favorable':all(x<0 for x in d)}
    lines+=['','主比較B128の判定（状態間で合算しない）：','']
    for stage,d in decisions.items():
        lines.append(f"- {stage}：k1が有利なのは{d['k1_favorable_seeds']}/3seed。"+('3seed一貫の改善を確認。' if d['all_seed_favorable'] else '3seed一貫の改善条件は満たさない。'))
    lines+=['','状態取得のvalidation精度（診断方策の学習精度ではない）：','','| seed | 初期 | 30秒時点 | 120秒時点 |','|---:|---:|---:|---:|']
    # Initial validation lives in an audit, milestone validation in acquisition history.
    for seed in range(3):
        vals=[]
        for stage in ['initial',30,120]:
            a=json.loads((ROOT/'audits'/f'{stage}-s{seed}.json').read_text());assert a['passed'];vals.append(a['validation']['accuracy']*100)
        lines.append(f'| {seed} | {vals[0]:.2f}% | {vals[1]:.2f}% | {vals[2]:.2f}% |')
    loops=[json.loads((ROOT/'states'/f's{seed}'/'FINISHED.json').read_text())['loop_seconds'] for seed in range(3)]
    lines+=['',f"状態取得ループ合計{sum(loops):.2f}秒、診断{summary['diagnostic_seconds']:.2f}秒。Graph準備・データ準備は別。layer-exampleはFLOPsではなく、出力層の損失計算・局所採点もあるため真の総費用比ではない。",'',
    '解釈：','',
    '主比較B128では初期は3seedともk8が有利、30秒・120秒は3seedともk1が有利だった。初期から出力層k1を一律適用する根拠にはならず、初期k8→途中から出力層のみk1という遅延切替が次の仮説となる。ただし基準方式の保存状態に対する単発更新の診断であり、k1方式自身が訪れる状態や最終精度・収束は未検証。切替時刻の最適性も調べていない。副比較B512の120秒ではseed0がk8有利であり、guardを増やしても優位が一貫するとは言えない。遅延切替は別の事前計画で試すべき仮説で、この実験では採用・学習しない。','',
    '検証：全seed・全16層のGraph/eager一致、隣接三値更新、全層suffix再構成、9状態のvalidation再評価、診断時の元モデル・checkpoint不変、両方策の隠れ層同一、提案とguardの非重複を確認。','',
    '計画：tdt_mnist/E38_INITIAL_INTERMEDIATE_PROTOCOL.md。結果：tdt_mnist/results/e38-v60-20260920/。states/に全9checkpoint、diagnostics/に288条件、audits/に9監査、by-stage-seed-guard.csvに詳細集計。']
    (HERE.parent/'doc/TDT-v6.0_E38_初期途中確認.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
    (ROOT/'report-source-sha256.json').write_text(json.dumps({str(Path(__file__).name):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
