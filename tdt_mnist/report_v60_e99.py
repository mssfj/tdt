"""Preregistered E99 report; reads validation summaries only."""
from pathlib import Path
import json
H=Path(__file__).resolve().parent
R=H/'results/e99-v60-20260921'
MODES=['rms','diverse','soft_guard','combined']
def main():
    parent=json.loads((H/'results/e71-v60-20260920/trajectories/s0/summary.json').read_text())['best_validation']
    results={};rows=[]
    for p in sorted((R/'screen').glob('*/summary.json')):
        d=json.loads(p.read_text());a=json.loads((p.parent/'audit.json').read_text())
        assert d['status']=='complete' and d['test_evaluations']==0 and a['passed'] and len(a['scalar_finite_difference'])==16
        c=d['config'];v=d['best_validation'];row=dict(seed=c['seed'],mode=c['mode'],accuracy=v['accuracy'],loss=v['loss'],learning_seconds=d['loop_seconds'])
        results[(c['seed'],c['mode'])]=row;rows.append(row)
    status='running_screen';selected=None;comparisons=[]
    if (R/'FINISHED-s0.json').exists() and all((0,m) in results for m in MODES):
        control=results[(0,MODES[0])]
        qualified=[m for m in ['combined'] if results[(0,m)]['accuracy']>control['accuracy'] and results[(0,m)]['loss']<control['loss'] and results[(0,m)]['accuracy']>=parent['accuracy']+.0004-1e-12 and results[(0,m)]['loss']<parent['loss'] and all(results[(0,m)]['accuracy']>=results[(0,j)]['accuracy'] and results[(0,m)]['loss']<=results[(0,j)]['loss'] for j in ['diverse','soft_guard'])]
        selected=min(qualified,key=lambda m:results[(0,m)]['loss']) if qualified else None
        selection=dict(parent=parent,qualified=qualified,selected=selected,screen=[results[(0,m)] for m in MODES],test_evaluations=0)
        (R/'SELECTION.json').write_text(json.dumps(selection,indent=2)+'\n')
        status='awaiting_resampling' if selected else 'failed_short_screen'
        if selected:
            for seed in [1,2]:
                if (seed,MODES[0]) in results and (seed,selected) in results:
                    a=results[(seed,MODES[0])];b=results[(seed,selected)]
                    comparisons.append(dict(seed=seed,passed=b['accuracy']>a['accuracy'] and b['loss']<a['loss'] and b['accuracy']>=parent['accuracy'],accuracy_delta=b['accuracy']-a['accuracy'],loss_delta=b['loss']-a['loss']))
            if len(comparisons)==2 and all((R/f'FINISHED-s{s}.json').exists() for s in [1,2]):status='passed_resampling' if all(c['passed'] for c in comparisons) else 'failed_resampling'
    report=dict(status=status,parent=parent,selected=selected,rows=rows,comparisons=comparisons,adopted=False,test_evaluations=0)
    (R/'report_status.json').write_text(json.dumps(report,indent=2)+'\n')
    if status in ['failed_short_screen','passed_resampling','failed_resampling']:(R/'FINAL_DECISION.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['E99 後半の探索組合せ比較','',f'状態: {status}。未採択。test評価0回。','', '| データ順seed | 条件 | CE選択validation精度 | CE | 学習秒 |','|---|---|---:|---:|---:|']
    for r in sorted(rows,key=lambda r:(r['seed'],r['mode'])):lines.append(f"| {r['seed']} | {r['mode']} | {100*r['accuracy']:.2f}% | {r['loss']:.8f} | {r['learning_seconds']:.2f} |")
    lines+=['','全条件同一のE71 seed0親（97.64%、CE0.07637000694）から開始、各30秒、B8192、統計reset。親の学習時間3765.13秒は別途必要。初期準備と数値監査時間はsummaryに別記。独立モデルseedの比較ではない。','候補は対照より高精度・低CE、かつ親より+0.04ポイント以上・低CEを要求。組合せ候補のみを選択対象とし、各単独方式にも精度とCEで劣らないことを要求。合格時のみ同一親で追加データ順2つの再現確認を対照と行う。']
    (H.parent/'doc/TDT-v6.0_E99_後半探索組合せ.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report))
if __name__=='__main__':main()
