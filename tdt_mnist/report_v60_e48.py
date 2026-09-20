"""Read-only report of frozen final accuracy runs, also usable while running."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_v59 import HERE,dump
ROOT=HERE/'results/e48-v60-20260920'
def main():
    refs=json.loads((HERE/'direct_edge_adoption_reference.json').read_text())['rows'];rows=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for seed in range(3):
        p=ROOT/'trajectories'/f's{seed}';m=p/'metrics.csv'
        if not m.exists():continue
        with m.open() as f:hist=list(csv.DictReader(f))
        ref=max([r for r in refs if int(r['seed'])==seed],key=lambda r:float(r['validation_accuracy']))
        selected=[];acc=float(hist[0]['accuracy']);times=[];loss=[];selected_loss=float('inf')
        for h in hist:
            if float(h['loss'])<selected_loss-1e-7:acc=float(h['accuracy']);selected_loss=float(h['loss'])
            selected.append(100*acc);times.append(float(h['seconds']));loss.append(float(h['best_loss']))
        done=(p/'summary.json').exists();s=json.loads((p/'summary.json').read_text()) if done else None
        row=dict(seed=seed,status='complete' if done else 'running',seconds=times[-1],selected_accuracy=s['best_validation']['accuracy'] if done else acc,reference_accuracy=float(ref['validation_accuracy']),best_ce=loss[-1],matched_seed_pass=s['matched_seed_pass'] if done else None)
        rows.append(row)
        axes[0].plot(times,selected,label=f'candidate seed{seed}')
        axes[0].axhline(100*float(ref['validation_accuracy']),ls='--',alpha=.5,label=f'v5.9 seed{seed}')
        axes[1].plot(times,loss,label=f'seed{seed}')
    axes[0].set(xlabel='Training clock (seconds)',ylabel='Accuracy at minimum validation CE (%)',ylim=(85,99));axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    axes[1].set(xlabel='Training clock (seconds)',ylabel='Minimum validation CE');axes[1].set_yscale('log');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'learning-curves.png',dpi=160);plt.close(fig)
    status=json.loads((ROOT/'FINAL_STATUS.json').read_text()) if (ROOT/'FINAL_STATUS.json').exists() else dict(status='running',adopted=False)
    dump(ROOT/'report-summary.json',dict(rows=rows,status=status,test_evaluations=0))
    report='''# E48 最終精度確認（進行状況）

方式は事前登録したSiLU＋高速直接辺64に固定。初期モデルから学習し、探索checkpointの継承なし。30秒まで隣接B128、1800秒まで全状態B2048、以後全状態B8192。最大7200秒/seed、事前登録したCE停滞条件で停止。候補選択・独立確認・validationは通常FP32。test使用0。

主指標はvalidation CE最小checkpointのaccuracy。下表が実行中の場合は途中経過であり、採択結果ではない。

| seed | 状態 | 時計秒 | 選択精度 | 基準精度 | 最小CE |
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(f"| {r['seed']} | {r['status']} | {r['seconds']:.1f} | {100*r['selected_accuracy']:.2f}% | {100*r['reference_accuracy']:.2f}% | {r['best_ce']:.6f} |" for r in rows)+'''

![learning curves](../tdt_mnist/results/e48-v60-20260920/learning-curves.png)

基準のv5.9最強直接辺方式はvalidation平均97.3866667%、全祖先を含む平均学習16543.3秒。候補は全学習時計に段階切替準備・validation・保存を含む。開始準備・データ準備はsummaryに別記し、最終時間比較に加える。曲線は初期準備を除く時計である。

seed0が基準未達なら残りの長時間seedを省略して短時間探索へ戻る。seed0/1/2がすべて通過しても追加seedの再現確認が必要。実行中に方式・停止基準を変更しない。

再現：preflight_v60_e48.py → train_v60_e48.py。既存不完了runがある場合は上書きせず状態を調べる。状況の再集計はreport_v60_e48.py。
'''
    (HERE.parent/'doc/TDT-v6.0_E48_最終精度確認.md').write_text(report)
    print(json.dumps(dict(rows=rows,status=status),ensure_ascii=False))
if __name__=='__main__':main()
