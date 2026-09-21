"""Read-only model inspection and reporting for the frozen final confirmation."""
import csv,json
from pathlib import Path
import torch
from experiment_v59 import HERE,dump
ROOT=HERE/'results/e122-v60-20260921'
def main():
    rows=[];curves=[]
    for seed in range(3):
        out=ROOT/'trajectories'/f's{seed}'
        if not (out/'best.pt').exists() or not (out/'metrics.csv').exists():continue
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
    lines=['# E122 出力行スコア正規化方式の最終精度確認','','原初期化から逆伝播なしで学習。9x10・99954三値重み・16層・ReLU・A8・固定scaleはSTEと共通。全座標有限差分感度の一次/二次モーメントで更新候補を順位付けする。beta1=0.9固定。候補スコアを各出力行のRMSで割る（下限1e-8）、全期間指数1。初期30秒は感度B128/r0.05・評価128、30秒で統計resetして感度B512/r0.05・評価512、900秒で統計resetして感度B8192/r0.01・評価8192。CE最小checkpointを選び、その精度でSTEと比較する。','','|seed|状態|候補精度|STE精度|差（ポイント）|候補CE|学習時計秒|','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['seed']}|{r['status']}|{100*r['accuracy']:.2f}%|{100*r['reference']:.2f}%|{100*(r['accuracy']-r['reference']):+.2f}|{r['loss']:.6f}|{r['learning_seconds']:.1f}|")
    status=json.loads((ROOT/'FINAL_STATUS.json').read_text()) if (ROOT/'FINAL_STATUS.json').exists() else dict(status='running',adopted=False,test_evaluations=0)
    lines+=['',f"実行判定：{status['status']}。採択未確定、test評価0。途中の値は最終精度ではない。初期準備・データ・監査費用は学習時計の外にあり、総費用へ別途加える。途中のgraph構築・評価・保存は学習時計内。",'', 'E71最終確認は97.64%でSTE未達。E120では初期、E121では途中の行正規化による改善を複数seedで再現した。E71と同じbatch配分で、候補順位の行正規化を加えた最終精度を確認する。E71との構成差、step数・時間差、seedの再現性を区別して報告する。']
    for r in rows:
        if r['summary']:
            s=r['summary'];lines+=['',f"seed{r['seed']}停止理由：{s['stop_reason']}。準備{s['preparation_seconds']:.3f}秒、データ{s['data_seconds']:.3f}秒、{s['steps']}試行、{s['accepted']}採択。"]
    for row in rows:
        if row['relative_ce_improvement_600s'] is not None:
            lines+=['',f"seed{row['seed']}の直近600秒のbest CE相対改善：{100*row['relative_ce_improvement_600s']:.4f}%（停滞閾値0.1%）。これは観測結果であり、停止は凍結した学習器が判定する。"]
    if (ROOT/'preflight.json').exists():
        p=json.loads((ROOT/'preflight.json').read_text());lines+=['',f"E122事前監査：{p['seconds']:.3f}秒。過去の最終確認と短時間探索費用も研究総費用として別途必要。"]
    (HERE.parent/'doc/TDT-v6.0_E122_最終精度確認.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'report_status.json',dict(rows=rows,final_status=status))
    print(json.dumps(dict(rows=[{k:v for k,v in r.items() if k!='summary'} for r in rows],final_status=status)))
if __name__=='__main__':main()
