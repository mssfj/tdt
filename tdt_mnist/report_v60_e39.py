"""Report fixed E39 pilot outcomes; no dataset/model evaluation."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e39-v60-20260920'
def main():
    assert json.loads((ROOT/'FINISHED.json').read_text())['status']=='complete'
    groups=[];summaries={};prefixes=[]
    for seed in range(3):
        prefix=json.loads((ROOT/'trajectories'/f'prefix-s{seed}'/'summary.json').read_text());prefixes.append(prefix)
        for method in ['baseline','switch']:
            out=ROOT/'trajectories'/f'{method}-s{seed}'
            s=json.loads((out/'summary.json').read_text());assert s['status']=='complete';summaries[seed,method]=s
            assert s['counts']['output_k1_steps']>0 if method=='switch' else s['counts']['output_k1_steps']==0
            with (out/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
            assert abs(min(float(r['val_loss']) for r in rows)-s['best_validation']['loss'])<1e-6
            assert s['final_step']==int(rows[-1]['step'])
            assert 120<=s['charged_loop_seconds']<130
        a,b=summaries[seed,'baseline'],summaries[seed,'switch'];assert a['start']==b['start']
        groups.append(dict(seed=seed,baseline_best_accuracy=100*a['best_validation']['accuracy'],switch_best_accuracy=100*b['best_validation']['accuracy'],accuracy_delta_pp=100*(b['best_validation']['accuracy']-a['best_validation']['accuracy']),baseline_best_loss=a['best_validation']['loss'],switch_best_loss=b['best_validation']['loss'],baseline_final_accuracy=100*a['final_validation']['accuracy'],switch_final_accuracy=100*b['final_validation']['accuracy'],final_accuracy_delta_pp=100*(b['final_validation']['accuracy']-a['final_validation']['accuracy']),baseline_final_loss=a['final_validation']['loss'],switch_final_loss=b['final_validation']['loss'],baseline_steps=a['final_step'],switch_steps=b['final_step'],actual_switch_seconds=b['config']['offset_seconds'],baseline_work=a['counts']['layer_examples'],switch_work=b['counts']['layer_examples']))
    aggregate={}
    for key in ['baseline_best_accuracy','switch_best_accuracy','accuracy_delta_pp','baseline_best_loss','switch_best_loss','baseline_final_accuracy','switch_final_accuracy','final_accuracy_delta_pp']:
        vals=[r[key] for r in groups];aggregate[key]=dict(mean=float(np.mean(vals)),sample_sd=float(np.std(vals,ddof=1)))
    physical=sum(s['physical_loop_seconds'] for s in summaries.values())+sum(s['physical_loop_seconds'] for s in prefixes)
    decision=dict(positive_seeds=sum(r['accuracy_delta_pp']>0 for r in groups),all_seed_improvement=all(r['accuracy_delta_pp']>0 for r in groups),primary='accuracy_at_min_validation_cross_entropy',test_evaluations=0)
    (ROOT/'summary.json').write_text(json.dumps(dict(groups=groups,aggregate=aggregate,decision=decision,physical_loop_seconds=physical),indent=2)+'\n')
    with (ROOT/'paired-results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
    lines=['# TDT-v6.0 E39：出力層k1への遅延切替・学習比較','','2026-09-20 UTC。共通prefix3runと分岐6runが完了。公式test評価0回。','',
    '各seedで最初の約30秒を全層k8で学習し、同一重み・乱数状態・更新番号から基準（全層k8継続）と切替（出力層のみk1）へ分岐した。共通部分を含む各120秒のpilot。提案/guard B128、16方向、半径0.05。切替時刻・方式は事前に固定した。','',
    '主比較はvalidation交差エントロピー最小のcheckpointの精度。最高精度のcheckpointを選んだ値ではない。平均±標本SDは3モデルseedで算出。','',
    '| seed | 基準精度 % | 切替精度 % | 差（ポイント） | 基準損失 | 切替損失 |','|---:|---:|---:|---:|---:|---:|']
    for r in groups:lines.append(f"| {r['seed']} | {r['baseline_best_accuracy']:.2f} | {r['switch_best_accuracy']:.2f} | {r['accuracy_delta_pp']:+.2f} | {r['baseline_best_loss']:.6f} | {r['switch_best_loss']:.6f} |")
    a,b,d=(aggregate[k] for k in ['baseline_best_accuracy','switch_best_accuracy','accuracy_delta_pp'])
    lines+=['',f"基準：{a['mean']:.4f}±{a['sample_sd']:.4f}%。切替：{b['mean']:.4f}±{b['sample_sd']:.4f}%。対応差：{d['mean']:+.4f}±{d['sample_sd']:.4f}ポイント。",'',
    f"切替が主比較で上回ったseed：{decision['positive_seeds']}/3。"+('全seedでのpilot精度改善を確認した。' if decision['all_seed_improvement'] else '全seedでの一貫した精度改善は確認できなかった。'),'',
    '副比較：120秒時点の最終状態。','','| seed | 基準精度 % | 切替精度 % | 差（ポイント） |','|---:|---:|---:|---:|']
    for r in groups:lines.append(f"| {r['seed']} | {r['baseline_final_accuracy']:.2f} | {r['switch_final_accuracy']:.2f} | {r['final_accuracy_delta_pp']:+.2f} |")
    lines+=['','費用と実行条件：','','| seed | 切替時点 秒 | 基準更新数 | 切替更新数 | 基準layer-example | 切替layer-example |','|---:|---:|---:|---:|---:|---:|']
    for r in groups:lines.append(f"| {r['seed']} | {r['actual_switch_seconds']:.3f} | {r['baseline_steps']} | {r['switch_steps']} | {r['baseline_work']} | {r['switch_work']} |")
    lines+=['',f'実際に実行した学習ループは合計{physical:.2f}秒。共通prefixは一度だけ実行し、比較上は両方式へ計上。Graph準備・データ準備・分岐状態復元・再評価監査は別。学習時計にvalidation評価・checkpoint保存を含み、最後の評価による超過を各summaryに記録した。layer-exampleはFLOPsではない。','',
    '検証：全seedのGraph/eager一致（全16層k8と出力層k1）、同じ摂動方向でのk1⊆k8、学習中の隣接三値制約・切替出力層の最大1変更、分岐開始の重み・乱数・更新番号一致、prefixファイル不変、選択bestと最終状態のvalidation損失再評価を確認。','',
    'この結論は120秒pilotのvalidationに限定する。600秒以降の収束、test精度、C8・STEに対する優位、30秒の最適性は未検証。過去のC8/STE結果とは今回の直接比較として扱わない。','',
    '学習曲線：tdt_mnist/results/e39-v60-20260920/learning-curves.png。事前計画：tdt_mnist/E39_SWITCH_LEARNING_PROTOCOL.md。全結果・checkpoint：tdt_mnist/results/e39-v60-20260920/。']
    (HERE.parent/'doc/TDT-v6.0_E39_切替学習比較.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharex=True,sharey=True)
    for seed,ax in enumerate(axes):
        for method in ['baseline','switch']:
            with (ROOT/'trajectories'/f'{method}-s{seed}'/'metrics.csv').open() as f:rr=list(csv.DictReader(f))
            xx=[float(r['seconds']) for r in rr];yy=[100*float(r['val_accuracy']) for r in rr]
            ax.plot(xx,yy,label=method)
            s=summaries[seed,method];bestrow=next(r for r in rr if int(r['step'])==s['best_step'])
            ax.scatter([float(bestrow['seconds'])],[100*float(bestrow['val_accuracy'])],s=30)
        ax.axvline(30,color='gray',linestyle=':',linewidth=1);ax.set_title(f'Seed {seed}');ax.set_xlabel('Charged training seconds');ax.grid(alpha=.2);ax.set_ylim(80,100)
    axes[0].set_ylabel('Validation accuracy (%)');axes[-1].legend();fig.suptitle('E39: baseline k8 vs output k1 after 30s (markers: minimum-CE checkpoint)');fig.tight_layout();fig.savefig(ROOT/'learning-curves.png',dpi=160);plt.close(fig)
    (ROOT/'report-source-sha256.json').write_text(json.dumps({Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
