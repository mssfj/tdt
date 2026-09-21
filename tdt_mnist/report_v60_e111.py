from pathlib import Path
import json
H=Path(__file__).resolve().parent
R=H/'results/e111-v60-20260921'
def main():
    results={};rows=[];comparisons=[]
    for p in sorted((R/'screen').glob('*/summary.json')):
        d=json.loads(p.read_text());a=json.loads((p.parent/'audit.json').read_text())
        assert d['status']=='complete' and d['test_evaluations']==0 and a['passed'] and len(a['scalar_finite_difference'])==16
        c=d['config'];v=d['best_validation'];row=dict(seed=c['seed'],mode=c['mode'],accuracy=v['accuracy'],loss=v['loss'],learning_seconds=d['loop_seconds'])
        rows.append(row);results[(c['seed'],c['mode'])]=row
    for seed in [0,1,2]:
        if (seed,'rms') in results and (seed,'both2048') in results:
            a=results[(seed,'rms')];b=results[(seed,'both2048')]
            comparisons.append(dict(seed=seed,accuracy_delta=b['accuracy']-a['accuracy'],loss_delta=b['loss']-a['loss'],passed=b['accuracy']>a['accuracy'] and b['loss']<a['loss']))
    complete=len(comparisons)==3 and all((R/f'FINISHED-s{s}.json').exists() for s in [0,1,2])
    mean_delta=sum(c['accuracy_delta'] for c in comparisons)/len(comparisons) if comparisons else None
    status='running'
    if complete:status='passed_short_replication' if all(c['passed'] for c in comparisons) and mean_delta>=.001-1e-12 else 'failed_short_replication'
    result=dict(status=status,rows=rows,comparisons=comparisons,mean_accuracy_delta=mean_delta,adopted=False,test_evaluations=0)
    (R/'report_status.json').write_text(json.dumps(result,indent=2)+'\n')
    if complete:(R/'FINAL_DECISION.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['E111 共通途中状態での評価バッチ比較','',f'状態: {status}。test0、未採択。','', '| seed | 方式 | CE選択精度 | CE | 学習秒 |','|---|---|---:|---:|---:|']
    for r in sorted(rows,key=lambda r:(r['seed'],r['mode'])):lines.append(f"| {r['seed']} | {r['mode']} | {100*r['accuracy']:.2f}% | {r['loss']:.8f} | {r['learning_seconds']:.2f} |")
    lines+=['','各seedで同一のE110 both512最終モデルを親に、統計reset・感度B512固定で評価512対2048を追加30秒比較。親学習約30秒は別途必要。全3seedで精度/CE改善かつ平均精度差+0.10pp以上を必要とする。最終精度やSTE超えの証明ではない。']
    (H.parent/'doc/TDT-v6.0_E111_途中評価バッチ.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
