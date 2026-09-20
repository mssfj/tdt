"""Read-only model inspection and reporting for the frozen final confirmation."""
import csv,json
from pathlib import Path
import torch
from experiment_v59 import HERE,dump
ROOT=HERE/'results/e71-v60-20260920'
def main():
    rows=[];curves=[]
    for seed in range(3):
        out=ROOT/'trajectories'/f's{seed}'
        if not (out/'best.pt').exists():continue
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
        assert ck['codes'].dtype==torch.int8 and ck['codes'].numel()==99954 and bool((ck['codes'].abs()<=1).all())
        assert ck['scales'].numel()==16 and bool((ck['scales']>0).all())
        v=ck['validation'];summary=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else None
        history=list(csv.DictReader((out/'metrics.csv').open()));history=[r for r in history if r.get('seconds') and r.get('accuracy') and r.get('loss')]
        last=history[-1];curves.append((seed,history))
        rows.append(dict(seed=seed,status=summary['status'] if summary else 'running',accuracy=v['accuracy'],loss=v['loss'],best_step=ck['step'],learning_seconds=summary['loop_seconds'] if summary else float(last['seconds']),reference=[.981,.985,.983][seed],summary=summary))
    for row in rows:
        history=next(hist for seed,hist in curves if seed==row['seed'])
        elapsed=float(history[-1]['seconds']);before=[v for v in history if float(v['seconds'])<=elapsed-600]
        row['relative_ce_improvement_600s']=(float(before[-1]['best_loss'])-float(history[-1]['best_loss']))/float(before[-1]['best_loss']) if before else None
        row['plateau_threshold']=.001
    lines=['# E71 後半精度を高める感度正規化方式の最終精度確認','','原初期化から逆伝播なしで学習。9x10・99954三値重み・16層・ReLU・A8・固定scaleはSTEと共通。全座標有限差分感度の一次/二次モーメントで更新候補を順位付けする。最初B128/r0.05、30秒で統計をリセットしてB512/r0.05へ移行、900秒で統計をリセットしてB8192/r0.01へ移行。CE最小checkpointを主指標とする。','','|seed|状態|候補精度|STE精度|差（ポイント）|候補CE|学習時計秒|','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['seed']}|{r['status']}|{100*r['accuracy']:.2f}%|{100*r['reference']:.2f}%|{100*(r['accuracy']-r['reference']):+.2f}|{r['loss']:.6f}|{r['learning_seconds']:.1f}|")
    status=json.loads((ROOT/'FINAL_STATUS.json').read_text()) if (ROOT/'FINAL_STATUS.json').exists() else dict(status='running',adopted=False,test_evaluations=0)
    lines+=['',f"実行判定：{status['status']}。採択未確定、test評価0。途中の値は最終精度ではない。初期準備・データ・監査費用は学習時計の外にあり、総費用へ別途加える。途中のgraph構築・評価・保存は学習時計内。",'', 'E67R2は最終97.04%でSTE未達だった。E68/E70の同一親モデルでの再標本化診断を根拠に、後半だけの精度向上を新しい固定スケジュールで検証する。E66の早期拡大未達の判定は変えていない。同一親の再標本化は独立モデルseed再現性ではない。']
    for r in rows:
        if r['summary']:
            s=r['summary'];lines+=['',f"seed{r['seed']}停止理由：{s['stop_reason']}。準備{s['preparation_seconds']:.3f}秒、データ{s['data_seconds']:.3f}秒、{s['steps']}試行、{s['accepted']}採択。"]
    for row in rows:
        if row['relative_ce_improvement_600s'] is not None:
            lines+=['',f"seed{row['seed']}の直近600秒のbest CE相対改善：{100*row['relative_ce_improvement_600s']:.4f}%（停滞閾値0.1%）。これは観測結果であり、停止は凍結した学習器が判定する。"]
    if (ROOT/'preflight.json').exists():
        p=json.loads((ROOT/'preflight.json').read_text());lines+=['',f"E71事前監査：{p['seconds']:.3f}秒。過去の最終確認と短時間探索費用も研究総費用として別途必要。"]
    (HERE.parent/'doc/TDT-v6.0_E71_最終精度確認.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'report_status.json',dict(rows=rows,final_status=status))
    print(json.dumps(dict(rows=[{k:v for k,v in r.items() if k!='summary'} for r in rows],final_status=status)))
if __name__=='__main__':main()
