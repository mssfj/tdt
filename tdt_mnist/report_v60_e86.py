"""Report the preregistered E86 comparisons without accessing test data."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e86-v60-20260921'
def main():
    rows=[];results={}
    for p in sorted((ROOT/'screen').glob('*/summary.json')):
        d=json.loads(p.read_text());a=json.loads((p.parent/'audit.json').read_text())
        assert d['status']=='complete' and d['test_evaluations']==0 and a['passed']
        assert len(a['scalar_finite_difference'])==16
        cfg=d['config'];v=d['best_validation'];seed=cfg['seed'];mode=cfg['mode']
        row=dict(seed=seed,mode=mode,accuracy=v['accuracy'],loss=v['loss'],learning_seconds=d['loop_seconds'])
        rows.append(row);results[(seed,mode)]=row
    screened=(ROOT/'FINISHED-s0.json').exists()
    selected=None
    if screened:
        control=results[(0,'relu')]
        qualified=[m for m in ['leaky05','silu'] if results[(0,m)]['accuracy']>=control['accuracy']+.003-1e-12 and results[(0,m)]['loss']<control['loss']]
        selected=min(qualified,key=lambda m:results[(0,m)]['loss']) if qualified else None
        (ROOT/'SELECTION.json').write_text(json.dumps(dict(selected=selected,qualified=qualified,seed=0,test_evaluations=0),indent=2)+'\n')
    comparisons=[]
    for seed in [1,2]:
        if (seed,'relu') in results and (seed,selected) in results:
            a=results[(seed,'relu')];b=results[(seed,selected)]
            comparisons.append(dict(seed=seed,accuracy_delta=b['accuracy']-a['accuracy'],loss_delta=b['loss']-a['loss'],passed=b['accuracy']>a['accuracy'] and b['loss']<a['loss']))
    complete=len(comparisons)==2 and all((ROOT/f'FINISHED-s{s}.json').exists() for s in [0,1,2])
    status='passed_short_replication' if complete and all(x['passed'] for x in comparisons) else 'failed_short_replication' if complete else 'running'
    if screened and selected is None:status='failed_short_screen';complete=True
    report=dict(status=status,selected=selected,rows=rows,comparisons=comparisons,adopted=False,test_evaluations=0)
    (ROOT/'report_status.json').write_text(json.dumps(report,indent=2)+'\n')
    if complete:(ROOT/'FINAL_DECISION.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['E86 感度方式での活性化比較','',f'状態: {status}。改善方式としては未採択。test評価0回。','', '| seed | 方式 | CE選択validation精度 | CE | 学習秒 |','|---|---|---:|---:|---:|']
    for r in sorted(rows,key=lambda r:(r['seed'],r['mode'])):lines.append(f"| {r['seed']} | {r['mode']} | {100*r['accuracy']:.2f}% | {r['loss']:.8f} | {r['learning_seconds']:.2f} |")
    lines+=['','各30秒。原初期化・活性化以外のモデル条件共通。seed0で対照+0.30ポイントかつ低CEを満たす候補からCE最小を選択。追加seed1/2の両方で精度とCE改善が必要。','数値監査・初期準備の時間はsummary.jsonに別記。短時間の改善は最終精度の改善を証明しない。活性化変更による差を学習則の改善と見なさず、候補が有望なら同じ活性化のBackprop+STE対照を用意して交差比較する。']
    (HERE.parent/'doc/TDT-v6.0_E86_感度方式活性化.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report))
if __name__=='__main__':main()
