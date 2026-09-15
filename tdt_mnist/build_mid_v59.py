"""Freeze an interim report without training, test access, or stopping runners."""
import csv
import hashlib
import io
import json
import statistics as st
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_v59 import ROOT, HERE
from report_v59 import collect
from plateau_v59 import lineage


def read(p):
    return json.loads(p.read_text())


def table(rows):
    return '\n'.join(' | '.join(map(str, row)) for row in rows)


def avg_sd(values, percent=False):
    vs=[v*(100 if percent else 1) for v in values]
    return f'{st.mean(vs):.3f} ± {st.stdev(vs):.3f}'


def main():
    now=datetime.now(timezone.utc)
    stamp=now.strftime('%Y%m%dT%H%M%SZ')
    out=HERE/'results'/f'v59-in-the-middle-{stamp}'
    out.mkdir()
    rows=collect()
    assert all(r['test_accuracy'] is None for r in rows), 'This interim template assumes test is still pending.'
    summaries={r['id']:read(ROOT/'runs'/r['id']/'summary.json') for r in rows}
    active=[]
    for p in sorted((ROOT/'runs').iterdir()):
        if p.is_dir() and (p/'config.json').exists() and p.name not in summaries:
            active.append(dict(id=p.name,config=read(p/'config.json'),progress=read(p/'progress.json') if (p/'progress.json').exists() else None))
    ids=list(summaries)+[a['id'] for a in active]
    curves={}
    active_steps={a['id']:a['progress']['step'] if a['progress'] else -1 for a in active}
    for name in ids:
        p=ROOT/'runs'/name/'metrics.csv'
        data=[]
        if p.exists():
            for r in csv.DictReader(io.StringIO(p.read_text())):
                if not r.get('val_loss') or not r.get('val_accuracy'):continue
                step=int(r.get('step',r.get('epoch')))
                if name in active_steps and step>active_steps[name]:continue
                data.append(dict(step=step,loss=float(r['val_loss']),accuracy=float(r['val_accuracy'])))
        curves[name]=data
    def fullcurve(name):
        return [r for node in lineage(name) for r in curves[node]]
    architecture=read(ROOT/'architecture_selection.json')
    plateau_records={p.name:read(p) for p in (ROOT/'plateau').glob('*.json')}
    snapshot=dict(snapshot_utc=now.isoformat(),completed_runs=len(rows),summaries=summaries,active=active,curves=curves,architecture=architecture,plateau=plateau_records,test_evaluations=0,selection='validation loss only; seed0 exploration; confirmation pending')
    (out/'snapshot.json').write_text(json.dumps(snapshot,indent=2,ensure_ascii=False)+'\n')
    with (out/'all_completed_runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lookup={r['id']:r for r in rows}
    current=read(ROOT/'plateau/E28-current-final.json')['id']
    direct='E28-direct-fine-rescue-s0'
    guard_active=next((a for a in active if 'guarded_c8' in a['id']),None)
    guarded=guard_active['id'] if guard_active else min((n for n,s in summaries.items() if s['config'].get('method')=='c8' and s['config'].get('guard') and n.startswith('E28-')),key=lambda n:summaries[n]['best_validation']['loss'])
    guard_curve=fullcurve(guarded)
    guard_best=min(guard_curve,key=lambda r:r['loss'])
    fixed=[lookup[f'E24-fixed-s{s}'] for s in range(3)]
    dynamic=[lookup[f'E24-dynamic-s{s}'] for s in range(3)]
    counts={e:sum(r['experiment']==e for r in rows) for e in sorted({r['experiment'] for r in rows})}
    lines=[
        '# TDT-v5.9_in_the_middle',
        '100k・16層の三値MNIST：backprop＋STE対照とTDT学習則の中間実験報告',
        f'記録固定時刻（UTC）：{now.isoformat()}',
        '',
        'これは中間報告である。実験は継続中で、最終版TDT-v5.9ではない。以下の数値は記録固定時点の保存結果から集計した。test精度は未評価であり、0%を意味しない。',
        f'完了run記録は{len(rows)}件、実行中は{len(active)}件。継続phaseも別runとして数え、run数を独立seed数とはみなさない。',
        '',
        '## 1. 現時点の要約',
        f'・backprop＋STEの固定スケール対照は3seedで学習完了。選択checkpointのvalidation精度は{avg_sd([r["validation_accuracy"] for r in fixed],True)}%（平均±標本SD）。',
        f'・調整後の現行C8則は探索seed0で126,000区間まで実行し、小更新設定の追加後も停止条件を満たした。validation損失で選択した精度は{lookup[current]["validation_accuracy"]*100:.2f}%、損失{lookup[current]["validation_loss"]:.6f}。',
        f'・guard付きC8は探索seed0で継続中。保存曲線の最小損失時点は{guard_best["step"]:,}区間、validation精度{guard_best["accuracy"]*100:.2f}%、損失{guard_best["loss"]:.6f}。最終到達点ではない。',
        f'・直接隣接辺の大batch方式は12,000区間まで完了し、validation精度{lookup[direct]["validation_accuracy"]*100:.2f}%、損失{lookup[direct]["validation_loss"]:.6f}。長期延長はこれから行う。',
        '・三値重み・固定スケール・共通モデルでSTEが高精度を得たため、現行TDTとの差を三値表現能力の不足だけで説明することはできない。',
        '・測定数とbatchを増やす方式、小更新、訓練guardに改善が見られた。一方、複数の設定・経路・計算量が変わる比較を含むため、改善幅をguard単独の因果効果とは断定しない。',
        '・TDT最終方策の追加seed確認、公式test評価、最終独立Oracle診断は未実施。ここから最終test差や統計的優位を結論しない。',
        '',
        '## 2. v5.8から引き継いだ問題設定',
        'v5.8のE21/E22では集合更新の平均Oracle損失変化が負であることを限定条件下で確認したが、到達精度やSTEとの最適化差を十分に説明していなかった。保持方式の優位も確定していない。旧E21/E22の最終testは未評価であり、今回の値へ転記しない。',
        '今回は同じ三値モデルを逆伝播で学習できるかを対照にし、現行TDTの長時間延長と更新品質の改善策を比較する。旧文書の要約だけでなく、新しいE23–E30の実測を記録する。',
        '',
        '## 3. 共通モデル・データ・選択規則',
        'モデル：入力81×90、7残差ブロック（各81×81を2枚）、出力10×81。合計16線形層、三値重み99,954個。バイアス・学習可能なNormゲインなし。層スケール16個は別枠。',
        '過去のE17–E20を参考にReLU、pre-RMSNorm、FP32残差ストリーム、A8を採用した。残差はh←h+g W2 ReLU(W1 RMSNorm(h))。E23でg=1/0.5/0.25を比較し、g=0.5を両方式の共通構造として選択した。全アーキテクチャの大域最適性を主張しない。',
        'A8は例ごとのabsmaxで量子化・復元してFP32 GEMMを行う。重みの三値性はforwardの整数コード{-1,0,+1}を指し、ネットワーク全演算が整数という意味ではない。',
        'STE固定スケールはTDTと同一の初期三値コード・固定スケールを使う。潜在FP32重みをAdamで更新し、forwardでは三値化する。動的スケールはalpha=mean(abs(w))。活性化量子化にも恒等STEを使う。TDTは逆伝播・STE・潜在FP32学習重みを使わない。',
        'MNIST train60,000をdata_seed5900の順列でvalidation5,000、学習50,000、独立診断5,000に非交差分割した。画像は9×10適応平均プーリング後に(x−0.1307)/0.3081で正規化する。公式testは10,000例。',
        '設定・checkpointはvalidation交差エントロピーで選ぶ。途中の最高accuracyと、最小lossのcheckpointのaccuracyは異なることがある。STEは損失差1e-5、TDTは1e-7を超える改善でbestを更新する。',
        '探索はseed0。STEはseed0/1/2完了。TDTの最終選択はseed0を再利用し、E29でseed1/2を同じphaseと予算で追加確認する予定。公式testは旧研究でも使用済みであり、完全に新しい未使用集合とは呼ばない。',
        '',
        '## 4. E23–E24：backprop＋STE',
        'E23は残差係数3通り×固定/動的スケール×学習率0.001/0.003の12条件、各seed0、最大40epoch。E24は選んだ共通構造と各方式の学習率で最大100epoch。batch128、Adam、停滞5epochごとにLR半減（下限1e-5）、30epoch以後20epoch改善なしで終了。',
        f'E23選択：{architecture["winner"]}。E24は3seed平均validation損失に基づき固定スケールを主対照として事前登録した。testによる選択はしていない。',
        table([['方式','validation精度 %（平均±SD）','validation損失（平均±SD）','test']]+[[label,avg_sd([r['validation_accuracy'] for r in group],True),avg_sd([r['validation_loss'] for r in group]),'未評価'] for label,group in [('STE固定',fixed),('STE動的',dynamic)]]),
        table([['E24 run','seed','選択epoch','validation %','loss']]+[[r['id'],r['seed'],r['best_step'],f'{r["validation_accuracy"]*100:.2f}',f'{r["validation_loss"]:.6f}'] for r in fixed+dynamic]),
        'E23全条件：',
        table([['run','残差係数','方式','lr','validation %','loss']]+[[r['id'],r['gain'],r['method'],summaries[r['id']]['config']['lr'],f'{r["validation_accuracy"]*100:.2f}',f'{r["validation_loss"]:.6f}'] for r in rows if r['experiment']=='E23']),
        '',
        '## 5. E25–E27：3,000区間の探索（seed0）',
        'Kは候補対の測定数、bは抽出座標数、Bは候補評価batch、kは最大同時更新数、θは発火閾値。直接辺方式はstayを含む2b+1候補を測るためKとカウンタ閾値を使わない。',
        'E25：現行C8則のK/b/k/θ/Bと保持。E26：実数証拠、ridge回帰、guard、層別選択、完全保持。E27：各座標の合法な単独隣接候補を直接測る方式。',
        table([['run','K','b','B','k','θ','guard','validation %','loss']]+[[r['id'],r['K'] if r['method']!='direct' else '—',r['b'],r['batch'],r['k'],r['threshold'] if r['method']!='direct' else '—',r['guard'],f'{r["validation_accuracy"]*100:.2f}',f'{r["validation_loss"]:.6f}'] for r in rows if r['experiment'] in ['E25','E26','E27']]),
        '同じ196,608,000候補例評価で、K64/B128を12,000区間続けた条件はvalidation90.62%、K256/B128を3,000区間は91.98%、K64/B512を3,000区間は91.62%。弱い測定を長く繰り返すより1区間の測定品質を上げる方が有利だった探索例であり、総FLOPsを揃えた比較ではない。',
        '',
        '## 6. E28：追加策・長期延長',
        '12kへの延長、スケール探索、KとBの組合せ、更新数縮小、直接辺B2048、ridge B512、C8のS下限0.003/0.01、層ごと独立Sを比較した。その後、現行C8、guard付きC8、直接辺方式を別々に停止確認へ進めている。',
        'guard：票から提案した集合更新を、別途抽出した訓練batchの同じ画像で更新前後それぞれ逐次forward評価し、更新後lossが低いときだけ集合全体を採用する。別batchは別抽出であり、画像集合の重複はあり得る。validation/Oracle/testは採否へ戻さない。',
        '現在のguard付きC8はK256、b32、B1024、k4、θ24、guard B2048。現行則からguard以外の条件も変わるため、差全体をguard単独の効果としない。追加forwardが必要であり、guard batch上の改善も全学習集合や汎化改善を保証しない。',
        table([['完了E28 run','終了区間','選択区間','validation %','loss']]+[[r['id'],r['end_step'],r['best_step'],f'{r["validation_accuracy"]*100:.2f}',f'{r["validation_loss"]:.6f}'] for r in rows if r['experiment']=='E28']),
        '実行中の固定時点の経過（最終結果ではない）：',
        table([['run','予定終了区間','記録済区間','現在validation %','現在loss']]+[[a['id'],(a['progress']['step'] if a['progress'] else 0)//1 if not a['config'].get('resume') else summaries[a['config']['resume']]['end_step']+a['config']['steps'],a['progress']['step'] if a['progress'] else '未記録',f'{a["progress"]["val_accuracy"]*100:.2f}' if a['progress'] else '未記録',f'{a["progress"]["val_loss"]:.6f}' if a['progress'] else '未記録'] for a in active]),
        '',
        '## 7. 頭打ちの判定と手順変更',
        '連続する2つの6,000区間窓で、累積最良validation損失の相対改善が各0.2%未満、累積最高validation精度の改善が各0.1ポイント未満なら停止とする。通常延長は最低24k、以後48k、96kまで倍増。96k以後は12k刻みで確認する。',
        '96k以後の間隔はguard付き96kが進行中の2026-09-15に改訂した。停止閾値は維持し、実行中runは中断しない。初期から固定されていた評価時点とは主張しない。履歴はamendments.mdに残す。',
        '通常設定が停止しても、kを1/4（最低1）へ下げる6kの追加策を試す。C8はθも8増やし、直接辺はmin_gainを0へ下げる。改善が戻れば再び停止まで延長する。',
        f'現行C8の最終確認：{current}。最後の2窓は相対loss改善0、最高accuracy改善0で合格。最小loss選択のaccuracyは94.42%、この経路の最高観測accuracyは{max(r["accuracy"] for r in fullcurve(current))*100:.2f}%。両者を区別する。',
        'これは有限の探索条件・探索seed0における経験的停止であり、全TDT学習則の理論的上限や大域収束を意味しない。',
        '',
        '## 8. E30：高精度STE解からの更新診断（完了分）',
        '固定スケールSTEの各seedの最良三値重みを初期値にして、現行C8、C8+guard、直接辺B512を各3,000区間適用した。初期→最後のvalidation変化を見る。TDTのゼロからの達成精度として数えない。',
    ]
    warm=[]
    for tag in ['c8','c8-guard','direct']:
        names=[f'E30-warm-{tag}-s{s}' for s in range(3)]
        initial=[read(ROOT/'runs'/n/'initial_validation.json')['accuracy'] for n in names]
        final=[summaries[n]['final_validation']['accuracy'] for n in names]
        warm.append([tag,avg_sd(initial,True),avg_sd(final,True),avg_sd([b-a for a,b in zip(initial,final)],True)])
    lines += [table([['方式','初期validation %（平均±SD）','最後validation %（平均±SD）','対応差 pt（平均±SD）']]+warm),
        '標準設定の更新を続けると高精度解のvalidationは低下した。guardは低下を抑えたが完全には防いでいない。全学習50,000例での初期/最終loss再評価は後続診断で行うため、この時点では学習損失の悪化と過学習を確定的に分離しない。',
        '',
        '## 9. 現時点で示唆される学習則の問題',
        '1) 到達可能な三値解と学習則の差：共通固定スケールモデルでSTEが高精度なので、現行則の停滞には最適化手順が関与すると考えられる。',
        '2) 更新の判断信号：候補対の損失差には多数の摂動と標本誤差が混ざる。K/B増加や直接辺測定の改善は信号品質の制約と整合するが、単一要因の因果証明ではない。',
        '3) 更新幅と再確認：小更新・guardで改善が戻る例があり、損失が小さくなってからも同じ更新を続ける設計には改善余地がある。',
        '4) 高精度解の維持：warm-start診断のvalidation低下は、学習が進んだ状態での更新採否にも問題が残ることを示唆する。独立Oracleと全学習集合の損失による確認は未完了。',
        '5) 計算費：精度改善には候補評価数を大きく増やしている。精度だけで有利とは結論せず、最終版では選定モデルの祖先経路を含む費用を比較する。',
        '',
        '## 10. 計算量・実装・検査の範囲',
        f'完了runの学習側forward例評価合計：{sum(s.get("train_forward_examples",0) for s in summaries.values()):,}。実行中runの分はこの合計から除く。探索・warm-start診断を含むが、逆伝播、validation、Oracle、test、Graph準備は別枠。総FLOPsという意味ではない。',
        f'完了runの学習ループ経過秒合計：{sum(s["seconds"] for s in summaries.values()):,.1f}秒。validation・保存を含み、準備と待機を除く。並行実行期間があるため一連の壁時計時間とは一致しない。',
        'C8の整数票・±127飽和規則は元実装に照合済み。本ホスト実装ではその値をNumPy float64で保持し、重みコードはint8、測定回数はint32。物理的な8bitカウンタのメモリ優位を測った比較ではない。',
        'GPUはRTX 5060 Ti、FP32 IEEE、TF32無効。固定STE/TDTの通常forward一致、STEの恒等勾配、元select_actionsとの400ケース照合、元accumulateとの24ケース各票一致、候補Graph/eager一致を事前検査した。',
        '候補BMMと通常逐次F.linearにはA8丸め境界による数値差がある。初期検査の最大loss差は0.0003848075866699219。guard/独立Oracleは逐次F.linearで測る。E21/E22と同じ全区間事後再構成や最終保存checkpoint一括監査が済んだとは主張しない。',
        'E28-floor-default対照は当時のキューrunと一時的に同じGPUで並行実行した。関係runの経過秒を単独GPU速度として比較しない。論理例評価数は個別計上する。',
        '',
        '## 11. 継続中の実験計画',
        '・E28：guard付きC8と直接隣接辺方式を停止まで延長し、小更新による再開を確認する。',
        '・E28：最良の隣接経路の後にfull-state（±1間の直接反転も可）をb16/B8192/k1/min_gain0/guard8192で6k試す。元の隣接TDTとは別のforward-only拡張。改善すれば停止まで延長する。',
        '・E28：その後b4・全学習50,000例・k1・full-state・min_gain0・guardなしを6k試す。復元抽出でなく全件を使いmini-batch標本誤差を除くが、BMM数値差は留保する。',
        '・full-stateと全件段階は直前経路のvalidation最良重みから開始し、乱数状態と区間番号は直前終了状態を引き継ぐ。その後の延長も同じ再開規則。',
        '・E29：現行則と最終最良経路を追加seed1/2で、選定されたphase/予算に沿って再現。探索seed0は再利用。追加拡張を選んだ場合は隣接段階の到達点も別群で報告する。',
        '・選択を固定後、公式testを選択checkpointにつき1回評価する。',
        '・E30：最終checkpointの独立1,024例で、標準化したC8/実数証拠、単独辺、集合干渉、非隣接反転を診断する。最適化済み方策の全履歴監査とは区別する。全学習50,000例で選定モデルとwarm-start端点のlossも評価する。',
        '・保存モデルのvalidation再現を監査し、最終TDT-v5.9本文・全表・図・データZIPを作成する。',
        '',
        '## 12. 中間成果物',
        table([['実験','完了run記録数']]+[[e,n] for e,n in counts.items()]),
        '本報告：doc/TDT-v5.9_in_the_middle.txt',
        '固定データ：'+str(out.relative_to(HERE.parent)),
        'snapshot.json（集計時点のsummary/途中経過/曲線）、all_completed_runs.csv（全完了run）、learning_curves.png、screening.png、STE_validation.png。',
        'ZIPには固定した完了runのconfig/summary/metrics/初期validation/source、実行中runの固定時点config/曲線/途中経過、関連プロトコルとコードを含む。MNIST画像・重みcheckpointは含まない。元の実験ディレクトリにはcheckpointを保持し、学習は継続する。',
        '本書生成処理はGPU学習・test評価・管理プロセス停止を行わない。',
    ]
    document='\n'.join(lines)+'\n'
    dest=HERE.parent/'doc/TDT-v5.9_in_the_middle.txt'
    dest.write_text(document)
    (out/dest.name).write_text(document)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for label,name in [('Tuned C8',current),('C8 + guard (ongoing)',guarded),('Direct adjacent (12k)',direct)]:
        data=fullcurve(name)
        axes[0].plot([r['step'] for r in data],[r['accuracy']*100 for r in data],label=label)
        axes[1].plot([r['step'] for r in data],[r['loss'] for r in data],label=label)
    axes[0].axhline(st.mean(r['validation_accuracy']*100 for r in fixed),color='gray',linestyle='--',label='STE fixed: 3-seed validation mean')
    axes[1].axhline(st.mean(r['validation_loss'] for r in fixed),color='gray',linestyle='--')
    axes[0].set_ylabel('Validation accuracy (%)');axes[1].set_ylabel('Validation cross entropy');axes[1].set_yscale('log')
    for ax in axes:ax.set_xlabel('TDT intervals');ax.grid(alpha=.25)
    axes[0].legend(fontsize=7,loc='lower right');fig.suptitle('INTERIM — TDT exploration seed 0; test not evaluated');fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=180);plt.close(fig)
    screen=sorted([r for r in rows if r['experiment'] in ['E25','E26','E27']],key=lambda r:r['validation_loss'],reverse=True)
    fig,ax=plt.subplots(figsize=(11,7));ax.plot([r['validation_accuracy']*100 for r in screen],range(len(screen)),'o');ax.set_yticks(range(len(screen)),[r['id'].replace('-s0','') for r in screen]);ax.set_xlabel('Validation accuracy (%) at selected checkpoint');ax.set_title('E25–E27: 3,000 intervals / seed 0');ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(out/'screening.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));values=[[r['validation_accuracy']*100 for r in g] for g in [fixed,dynamic]]
    for i,vs in enumerate(values):ax.scatter([i-.06,i,i+.06],vs,s=30,alpha=.65)
    ax.errorbar([0,1],[st.mean(vs) for vs in values],yerr=[st.stdev(vs) for vs in values],fmt='ks',capsize=5,label='Mean ± sample SD');ax.set_xticks([0,1],['STE fixed','STE dynamic']);ax.set_ylabel('Validation accuracy (%)');ax.set_title('E24 / 3 seeds — test not evaluated');ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'STE_validation.png',dpi=180);plt.close(fig)
    for name in ids:
        folder=out/'runs'/name;folder.mkdir(parents=True)
        source=ROOT/'runs'/name
        if name in summaries:
            for filename in ['config.json','summary.json','metrics.csv','initial_validation.json','source.py']:
                if (source/filename).exists():(folder/filename).write_bytes((source/filename).read_bytes())
        else:
            a=next(a for a in active if a['id']==name)
            (folder/'config.json').write_text(json.dumps(a['config'],indent=2)+'\n')
            (folder/'progress_snapshot.json').write_text(json.dumps(a['progress'],indent=2)+'\n')
            (folder/'curve_snapshot.json').write_text(json.dumps(curves[name],indent=2)+'\n')
    for filename in ['amendments.md','architecture_selection.json','E24-reference-selection.json','E23-preflight.json','E23-vote-audit.json','E23-selection-audit.json','E23-data-split-audit.json','E23-data-split-ids.npz','runtime_environment.json','base_sources.json','E28-fullstate-action-audit.json','E28-equal-example-budget.json','E30-warm-summary.json']:
        if (ROOT/filename).exists():(out/filename).write_bytes((ROOT/filename).read_bytes())
    sources=list(HERE.glob('*v59.py'))+[HERE/'E23_E30_V59_PROTOCOL.md']+[HERE/n for n in read(ROOT/'base_sources.json')]
    for p in sources:
        folder=out/'code';folder.mkdir(exist_ok=True);(folder/p.name).write_bytes(p.read_bytes())
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    (out/'sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    archive=HERE.parent/'doc/TDT-v5.9_in_the_middle_実験データ.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in out.rglob('*'):
            if p.is_file():z.write(p,Path(out.name)/p.relative_to(out))
    print(json.dumps(dict(report=str(dest),archive=str(archive),snapshot=str(out),completed_runs=len(rows),active=[a['id'] for a in active],snapshot_utc=now.isoformat()),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
