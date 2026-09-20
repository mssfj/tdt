"""E41 confirmation outcome report, saved data only."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e41-v60-20260920'
KS=[0,1,2,4,8,16,32]
def main():
    assert json.loads((ROOT/'FINISHED.json').read_text())['runs']==6
    pairs=[];summaries={};histograms=[]
    for seed in range(3,6):
        assert json.loads((ROOT/'audits'/f's{seed}.json').read_text())['passed']
        for method in ['baseline','adaptive']:
            out=ROOT/'trajectories'/f'{method}-s{seed}';s=json.loads((out/'summary.json').read_text());summaries[seed,method]=s
            assert s['status']=='complete' and s['test_evaluations']==0
            chosen=np.array(s['chosen_k_by_time_layer']);accepted=np.array(s['accepted_k_by_time_layer'])
            assert chosen.sum()==s['steps'] and accepted.sum()==s['counts']['accepted'] and np.all(accepted<=chosen)
            assert 120<=s['loop_seconds']<130
            with (out/'metrics.csv').open() as f:rr=list(csv.DictReader(f))
            assert abs(min(float(r['val_loss']) for r in rr)-s['best_validation']['loss'])<1e-6
            if method=='adaptive':
                for t,label in enumerate(s['time_buckets']):
                    for j,k in enumerate(KS):histograms.append(dict(seed=seed,time=label,k=k,selected=int(chosen[t,:,j].sum()),accepted=int(accepted[t,:,j].sum())))
        a,b=summaries[seed,'baseline'],summaries[seed,'adaptive']
        pairs.append(dict(seed=seed,baseline_accuracy=100*a['best_validation']['accuracy'],adaptive_accuracy=100*b['best_validation']['accuracy'],delta_pp=100*(b['best_validation']['accuracy']-a['best_validation']['accuracy']),baseline_loss=a['best_validation']['loss'],adaptive_loss=b['best_validation']['loss'],baseline_final_accuracy=100*a['final_validation']['accuracy'],adaptive_final_accuracy=100*b['final_validation']['accuracy'],baseline_steps=a['steps'],adaptive_steps=b['steps'],baseline_work=a['counts']['layer_examples'],adaptive_work=b['counts']['layer_examples'],baseline_seconds=a['loop_seconds'],adaptive_seconds=b['loop_seconds']))
    aggregate={k:dict(mean=float(np.mean([r[k] for r in pairs])),sample_sd=float(np.std([r[k] for r in pairs],ddof=1))) for k in ['baseline_accuracy','adaptive_accuracy','delta_pp','baseline_loss','adaptive_loss','baseline_final_accuracy','adaptive_final_accuracy']}
    decision=dict(all_seed_improvement=all(r['delta_pp']>0 for r in pairs),positive_seeds=sum(r['delta_pp']>0 for r in pairs),mean_improvement=aggregate['delta_pp']['mean']>0,primary='accuracy_at_min_validation_CE')
    (ROOT/'summary.json').write_text(json.dumps(dict(pairs=pairs,aggregate=aggregate,decision=decision,physical_loop_seconds=sum(s['loop_seconds'] for s in summaries.values()),test_evaluations=0),indent=2)+'\n')
    for name,rr in [('paired-results.csv',pairs),('cardinality-by-time.csv',histograms)]:
        with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    lines=['# TDT-v6.0 E41：適応更新数の追加seed確認','','2026-09-20 UTC。E40から方式を変更せず、追加seed3/4/5で2方式×各120秒を確認。公式test・diagnostic評価0回。設計に使ったseed0/1/2とは別集計だが、validation集合は同じ利用済み集合。','',
    '提案法：出力摂動の推定で候補を順位付けし、各層の変更数0/1/2/4/8/16/32を別train B128の実測損失で選択する。さらに独立train B128で改善した候補だけを適用する。提案batchもB128で、3batchは各更新で非重複。隣接三値変更のみ、逆伝播・潜在連続重みなし。','',
    '対照は同じ候補生成器の固定k8＋独立guard。候補選択の追加計算時間を含めて両方式120秒。各seedは同じ初期状態・scheduler seedから開始。E39とはbatch非重複の条件が異なるため、今回の対照を直接比較に使う。','',
    '主比較はvalidation CE最小checkpointの精度（最大accuracyで選択しない）。平均±標本SDは3モデルseed。','',
    '| seed | 固定k8精度 % | 適応選択精度 % | 差 ポイント | 固定k8 CE | 適応選択 CE |','|---:|---:|---:|---:|---:|---:|']
    for r in pairs:lines.append(f"| {r['seed']} | {r['baseline_accuracy']:.2f} | {r['adaptive_accuracy']:.2f} | {r['delta_pp']:+.2f} | {r['baseline_loss']:.6f} | {r['adaptive_loss']:.6f} |")
    a,b,d=(aggregate[k] for k in ['baseline_accuracy','adaptive_accuracy','delta_pp'])
    lines+=['',f"固定k8：{a['mean']:.4f}±{a['sample_sd']:.4f}%。適応選択：{b['mean']:.4f}±{b['sample_sd']:.4f}%。対応差：{d['mean']:+.4f}±{d['sample_sd']:.4f}ポイント。",'',f"主比較で上回ったseedは{decision['positive_seeds']}/3。"+('この120秒pilotでは一貫した精度改善を確認した。' if decision['all_seed_improvement'] else '一貫した精度改善は確認できなかった。'),'',
    '副比較・費用：','','| seed | 固定k8 最終精度 % | 適応選択 最終精度 % | 固定k8 更新数 | 適応選択 更新数 | 固定k8 work | 適応選択 work |','|---:|---:|---:|---:|---:|---:|---:|']
    for r in pairs:lines.append(f"| {r['seed']} | {r['baseline_final_accuracy']:.2f} | {r['adaptive_final_accuracy']:.2f} | {r['baseline_steps']} | {r['adaptive_steps']} | {r['baseline_work']} | {r['adaptive_work']} |")
    lines+=['','適応選択で実際に受理された変更数枠の分布（3seed・全層合算、枠内で変更できる座標数が少なければ実変更数は枠以下）：','','| 時間 秒 | k1 | k2 | k4 | k8 | k16 | k32 |','|---|---:|---:|---:|---:|---:|---:|']
    for label in ['0-30','30-60','60-120']:
        counts=[sum(r['accepted'] for r in histograms if r['time']==label and r['k']==k) for k in KS[1:]];total=sum(counts)
        lines.append('| '+label+' | '+' | '.join(f'{100*n/total:.1f}%' if total else '0%' for n in counts)+' |')
    lines+=['',f"学習ループ合計{sum(s['loop_seconds'] for s in summaries.values()):.2f}秒。Graph/data準備・数値監査は別。workは通過線形層×例数であり、局所採点等を含む総FLOPsではない。追加選択費用は適応方式に計上した。",'',
    '検証：各seed全16層のGraph/eager一致、従来実装のk8との完全一致、候補の合法性と包含関係、候補評価の通常forwardとの一致、独立確認評価、全学習中の三値制約、best/lastのvalidation損失再評価を確認。','',
    '限界：結果は120秒pilotのvalidationに限定する。長時間収束、未使用test、C8/STEとの直接比較は未実施。この複合変更では最大変更数増大と実測選択・独立確認の寄与を分離していない。','',
    '計画：tdt_mnist/E41_CONFIRMATION_PROTOCOL.md。全結果：tdt_mnist/results/e41-v60-20260920/。学習曲線learning-curves.png、変更数cardinality-by-time.csv、全checkpointはtrajectories/。']
    (HERE.parent/'doc/TDT-v6.0_E41_追加seed確認.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharex=True,sharey=True)
    for seed,ax in zip(range(3,6),axes):
        for method in ['baseline','adaptive']:
            with (ROOT/'trajectories'/f'{method}-s{seed}'/'metrics.csv').open() as f:rr=list(csv.DictReader(f))
            ax.plot([float(r['seconds']) for r in rr],[100*float(r['val_accuracy']) for r in rr],label=method)
            best=next(r for r in rr if int(r['step'])==summaries[seed,method]['best_step']);ax.scatter([float(best['seconds'])],[100*float(best['val_accuracy'])],s=25)
        ax.set_title(f'Seed {seed}');ax.set_xlabel('Training seconds');ax.set_ylim(75,100);ax.grid(alpha=.2)
    axes[0].set_ylabel('Validation accuracy (%)');axes[-1].legend();fig.suptitle('E41 confirmation: fixed k8 vs adaptive k (markers: minimum-CE checkpoint)');fig.tight_layout();fig.savefig(ROOT/'learning-curves.png',dpi=160);plt.close(fig)
    (ROOT/'report-source-sha256.json').write_text(json.dumps({Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
