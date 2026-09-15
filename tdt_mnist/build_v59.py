"""Build TDT-v5.9 only after all training, test and audits have completed."""
import csv
import hashlib
import json
import statistics as st
import zipfile
from datetime import datetime,timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_v59 import ROOT,HERE,dump
from report_v59 import collect
from plateau_v59 import curve,plateau,lineage

LABELS={'ste_fixed':'backprop+STE／固定スケール','ste_dynamic':'backprop+STE／動的スケール','current':'現行C8 TDT（調整後）','improved':'探索最良forward-only拡張','adjacent_improved':'隣接制約下の最良拡張'}

def read(path):return json.loads(path.read_text())
def avg_sd(values,percent=False):
    values=[v*(100 if percent else 1) for v in values]
    return f'{st.mean(values):.3f} ± {st.stdev(values):.3f}'
def table(rows):return '\n'.join(' | '.join(map(str,row)) for row in rows)

def main():
    assert (ROOT/'FINISHED.json').exists(),'Study still running'
    assert read(ROOT/'E30-checkpoint-audit.json')['passed']
    groups=read(ROOT/'final_selection.json')['groups'];rows=collect();lookup={r['id']:r for r in rows}
    ref=read(ROOT/'E24-reference-selection.json')['reference_group']
    assert all(lookup[n]['test_accuracy'] is not None for ids in groups.values() for n in ids)
    metrics={k:dict(test_accuracy=st.mean(lookup[n]['test_accuracy'] for n in ids),validation_loss=st.mean(lookup[n]['validation_loss'] for n in ids)) for k,ids in groups.items()}
    current_gap=100*(metrics[ref]['test_accuracy']-metrics['current']['test_accuracy'])
    improved_gap=100*(metrics[ref]['test_accuracy']-metrics['improved']['test_accuracy'])
    now=datetime.now(timezone.utc).isoformat()
    lines=['# TDT-v5.9 離散状態遷移学習理論',f'E23–E30：100k・16層の三値STE対照とTDTの到達点／生成UTC {now}',
    '', '本版の新規結果は冒頭に収録する。末尾のv5.8全文は歴史的記録であり、そのtest未評価や旧条件を本実験へ読み替えない。',
    '本稿の集計処理は保存済み結果のみを使用し、新規学習やtest再評価を行わない。',
    '', '## 1. 結論',
    f'validationで事前選定したSTE基準は{LABELS[ref]}。test平均は{100*metrics[ref]["test_accuracy"]:.3f}%。',
    f'現行C8 TDTのtest平均は{100*metrics["current"]["test_accuracy"]:.3f}%、STE基準との差は{current_gap:.3f}ポイント。',
    f'探索全体の最良forward-only拡張のtest平均は{100*metrics["improved"]["test_accuracy"]:.3f}%、STE基準との差は{improved_gap:.3f}ポイント。',
    '非隣接反転を許したfull-state拡張を選んだ場合、その結果は元の隣接TDTの達成精度とは区別し、隣接制約下の到達点も別群で示す。',
    '上記は同じ99,954三値重み・16線形層・データ分割の比較。探索seed0と追加確認seed1/2を区別する。',
    '頭打ちは事前指定したvalidationの改善幅による経験的判定であり、全アーキテクチャ・全学習則の理論的上限ではない。',
    '', '## 2. アーキテクチャと対照の設計',
    '過去のE17–E20からReLU、pre-RMSNorm、FP32残差ストリーム、A8を採用した。深さを増やすだけの改善やA4の優位は旧実験で確認されていなかった。',
    '入力81×90、7残差ブロック（各81×81を2枚）、出力10×81。線形層は16、三値重みは99,954。バイアス・学習可能なNormゲインなし。層スケール16個は別に記載する。',
    'h←h+g·W2 ReLU(W1 RMSNorm(h))。E23でg=1/0.5/0.25を比較し、validation損失でg=0.5を選択。以後、両学習方式で共通。',
    'A8は線形入力の例ごとのabsmax量子化、整数コードを復元してFP32 GEMMを行う。FP32残差、RMSNorm、損失を含む演算全体が三値または整数という意味ではない。',
    '固定スケールSTEはTDTと同じ初期三値コード・固定スケールを使い、潜在FP32重みをAdamで更新する。動的スケールSTEはalpha=mean(abs(w))を使う。いずれもforwardの重みは三値。',
    'C8は整数票・±127の飽和規則を指す。本版のホスト実装ではカウンタ数値をNumPy float64で保持し、三値重みコードはint8で保持する。C8値域の学習則の検証であり、8bitカウンタの実メモリ節約を測ったものではない。',
    'TDTは逆伝播・STE・潜在FP32学習重みを使わない。スケール探索の条件だけは層スケールを訓練損失の比較で更新する。',
    '', '## 3. データ・モデル選択・test',
    'MNIST training 60,000をdata_seed=5900の順列でvalidation[0:5000]、training[5000:55000]、診断[55000:60000]へ非交差分割。9×10適応平均プーリング、(x−0.1307)/0.3081。',
    '学習50,000例、validation5,000例、独立診断5,000例。testは公式10,000例。STEはbatch128で各epochをシャッフルし末尾の不足batchを落とす。',
    '設定とcheckpointはvalidation交差エントロピーで選択し、testは最終選択記録を保存してから各選択モデルにつき1回だけ評価した。test最高値で設定を選んでいない。',
    '公式testは旧文書の探索・報告でも使用済みで、新しい未使用評価集合ではない。3seed・逐次探索のため、汎化性能の最適性や有意差を確定しない。',
    '', '## 4. E23–E24：STEの調整と最終対照',
    'E23は残差係数3通り×固定/動的スケール×学習率0.001/0.003の12条件、各seed0、最大40epoch。',
    'E24は共通構造で各スケール方式の学習率を選び、seed0/1/2を最大100epoch学習。Adam、停滞5epochごとにLR半減、下限1e-5、30epoch以降20epoch改善なしで早期終了。',
    'E24の3seed平均validation損失で固定スケールを主基準に選択し、test前にE24-reference-selection.jsonへ保存した。動的スケールも併記する。',
    '', '## 5. 最終精度（平均±標本SD、3seed）']
    lines.append(table([['方式','validation精度 %','validation損失','test精度 %','test損失']]+[[LABELS[k],avg_sd([lookup[n]['validation_accuracy'] for n in ids],True),avg_sd([lookup[n]['validation_loss'] for n in ids]),avg_sd([lookup[n]['test_accuracy'] for n in ids],True),avg_sd([lookup[n]['test_loss'] for n in ids])] for k,ids in groups.items()]))
    paired=[]
    for key in ['current','improved']:
        differences=[100*(lookup[a]['test_accuracy']-lookup[b]['test_accuracy']) for a,b in zip(groups[ref],groups[key])]
        mean=st.mean(differences);sd=st.stdev(differences);half=4.30265273*sd/(3**.5)
        paired.append([LABELS[key],f'{mean:.3f} ± {sd:.3f}',f'[{mean-half:.3f}, {mean+half:.3f}]'])
    lines.append(table([['STE基準−TDT','対応seed差 平均±SD (pt)','探索的95% CI']]+paired))
    lines.append('CIは3seedの対応差にt(df=2)を用いたもの。設定探索、多重比較、データ標本誤差を含む保証ではない。')
    lines.extend(['','seed0は設定探索に使用し、TDTでは選ばれたE28の結果を再利用する。E29でseed1/2を同じ段階的手順で実行する。seed0を新しい独立反復として数えない。',
    '', '## 6. E25–E27：初期探索',
    '各条件3,000区間、seed0。E25は現行C8則のK・b・閾値・同時更新数・batch・保持、E26は実数証拠・ridge推定・訓練guard・層別選択、E27は単独隣接辺を直接測定する方式を比較した。',
    '直接辺方式は選択b座標それぞれの±隣接候補とstayを測定し、有益な候補を最大k個選ぶ。直接辺方式の候補数は2b+1で、設定ファイルに残るKとカウンタ閾値はこの方式では使わない。現行票蓄積則そのものではなく、離散forward-only学習の診断・改善方式として区別する。',
    'guardは学習集合から別に取ったbatchで集合更新の前後を逐次forward比較し、損失が減るときのみ適用する。独立診断集合やvalidationの値を更新採否へ戻さない。'])
    screen=[r for r in rows if r['experiment'] in ['E25','E26','E27']]
    lines.append(table([['条件','validation精度 %','validation損失','選択区間']]+[[r['id'],f'{100*r["validation_accuracy"]:.3f}',f'{r["validation_loss"]:.6f}',r['best_step']] for r in screen]))
    lines.extend(['','同じ196,608,000候補例評価で、K64/b128/k16/B128を12,000区間続ける条件はvalidation90.62%、K256/B128を3,000区間学習する条件は91.98%、K64/B512を3,000区間学習する条件は91.62%だった。',
    'これは単に弱い更新を繰り返すより1区間あたりの測定・標本を増やす方が有利だった記述的結果である。全計算費を統制した因果推論や普遍的最適Kの証明ではない。',
    '', '## 7. E28：延長、追加介入、頭打ち判定',
    '有力経路を12,000区間へ延長し、スケール探索、Kとbatchの組合せ、更新数縮小、単独辺batch2048、回帰batch512を追加した。さらに少数座標・大batchのノイズ低減、S下限0.003/0.01、層別の独立Sを試した。',
    '停止基準は、連続する2つの6,000区間窓で、累積最良validation損失の相対改善が各0.2%未満、累積最高validation精度の改善が各0.1ポイント未満。少なくとも24,000区間まで延長し、改善が続く場合はさらに延長する。',
    '現行C8、C8+guard、有力な直接辺系の経路をそれぞれ停止基準まで延長し、短期順位だけで最終到達点を決めない。通常延長は24k→48k→96kまで倍増し、それ以後は12k刻みで確認する。96k以後の間隔はguard付き96kの進行中に変更した実行計画であり、初期から固定された評価時点ではない。停止基準自体は変えていない。',
    '通常延長が停止基準を満たしても更新数縮小を追加し、直接辺方式ではmin_gainを0へ下げた。改善が再開する場合はその経路も再び停止基準まで続けた。',
    '隣接制約下の最良経路の後に、各座標の他の2つの三値状態を測定するfull-state拡張を6000区間試した。b16/B8192/k1、min_gain0、訓練guard8192。±1間の直接反転を許す別のforward-only拡張であり、元の隣接制約を満たすTDTとは分ける。改善すれば再び停止基準まで延長する。',
    'さらに最良経路から、b4・学習50000例全件・k1・full-state・min_gain0・guardなしの6000区間を試した。復元抽出ではなく全学習集合を毎回使い、測定のmini-batch標本誤差を除く。候補BMMと通常forwardの数値差は残る。改善すれば停止基準まで延長する。',
    'full-state段階と全件段階は、直前経路のvalidation最良重みへ戻して開始する。乱数状態と区間番号は終了時点を引き継ぎ、追加seedでも同じ再開規則を使う。',
    'この停止基準は探索seed0の学習経路に適用する。追加seed1/2は選定された同じ手順・区間予算の確認であり、各seed固有の最適化限界を証明するものではない。'])
    extended=[r for r in rows if r['experiment']=='E28']
    lines.append(table([['E28条件','終了区間','選択区間','validation精度 %','validation損失']]+[[r['id'],r['end_step'],r['best_step'],f'{100*r["validation_accuracy"]:.3f}',f'{r["validation_loss"]:.6f}'] for r in extended]))
    for k in ['current','improved']:
        name=groups[k][0];p=plateau(name);s=read(ROOT/'runs'/name/'summary.json')
        lines.append(f'{LABELS[k]}：{name}、終了{s["end_step"]}区間、選択{s["best_step"]}区間、停止基準={p["passed"]}。')
        lines.append('設定経路：'+' → '.join(lineage(name)))
        for c in p['checks']:lines.append(f'窓終端{c["stop"]}：相対損失改善{100*c["relative_loss_improvement"]:.5f}%、精度改善{100*c["accuracy_improvement"]:.5f}ポイント。')
    lines.extend(['','## 8. E30：高精度解からの更新診断',
    '固定スケールSTEの最良三値重みを初期値にして、C8、C8+guard、単独辺B512を各3,000区間動かした。これはTDTのゼロからの学習結果ではなく、高精度状態での更新の振る舞いを測る診断である。'])
    warm=[]
    for tag in ['c8','c8-guard','direct']:
        names=[f'E30-warm-{tag}-s{s}' for s in range(3)]
        initial=[read(ROOT/'runs'/n/'initial_validation.json')['accuracy'] for n in names]
        final=[lookup[n]['final_validation_accuracy'] for n in names]
        warm.append([tag,avg_sd(initial,True),avg_sd(final,True),avg_sd([b-a for a,b in zip(initial,final)],True)])
    lines.append(table([['方式','初期validation %','最終validation %','対応差 ポイント']]+warm))
    endpoints={r['id']:r for r in read(ROOT/'E30-training-endpoints.json')['rows']}
    lines.append('同じ初期・最終モデルを学習50,000例全体で事後評価した損失：')
    train_warm=[]
    for tag in ['c8','c8-guard','direct']:
        names=[f'E30-warm-{tag}-s{s}' for s in range(3)]
        train_warm.append([tag,avg_sd([endpoints[n]['initial']['loss'] for n in names]),avg_sd([endpoints[n]['last']['loss'] for n in names])])
    lines.append(table([['方式','初期train損失','最終train損失']]+train_warm))
    lines.append('validation悪化だけから有害な最適化と決めず、学習損失も悪化したのか、学習損失は改善して過学習が進んだのかを区別する。')
    lines.extend(['','## 9. E30：独立Oracle診断',
    '最終checkpointで64座標集合を8回抽出し、同じ候補対の損失差からC8票と実数証拠を作った。stay・全単独隣接辺・非隣接反転・実際の隣接集合更新を、学習から分離した診断集合の1,024例で逐次GPU forward評価した。',
    '診断設定はK64・b64・batch128・k16・閾値8で標準化したもので、最終モデルの実際の学習設定と同一とは限らない。最適化済みの全更新を再現した監査とは区別する。',
    '8回は同一checkpoint上の座標集合の反復であり、8個の独立seed・独立学習モデルではない。下表はまず各seedで平均し、次に3seedの平均±標本SDを計算する。負の集合Δが改善。'])
    oracle_rows=[]
    for k,ids in groups.items():
        for variant in ['c8','float']:
            means=[];actions=[];inter=[]
            for name in ids:
                rs=[r for r in read(ROOT/'diagnostics'/f'E30-{name}.json')['rows'] if r['variant']==variant]
                means.append(st.mean(r['delta'] for r in rs));actions.append(st.mean(r['action_accuracy'] for r in rs));inter.append(st.mean(r['interaction'] for r in rs))
            oracle_rows.append([LABELS[k],variant,f'{st.mean(means):+.7f} ± {st.stdev(means):.7f}',avg_sd(actions,True),f'{st.mean(inter):+.7f}'])
    lines.append(table([['対象モデル','証拠方式','集合Δ（平均±SD）','単独行動正解率 %','集合相互作用 平均']]+oracle_rows))
    barriers=[]
    for key,ids in groups.items():
        values=[]
        for name in ids:
            rs=[r for r in read(ROOT/'diagnostics'/f'E30-{name}.json')['rows'] if r['variant']=='c8']
            values.append(st.mean(r['flip_only_improvement_fraction'] for r in rs))
        barriers.append([LABELS[key],avg_sd(values,True)])
    lines.append('境界状態±1のうち、隣接0への改善が1e-5の許容幅内で見つからず、反対符号への直接反転だけが1e-5を超えて改善した座標の割合：')
    lines.append(table([['対象モデル','反転のみ改善する座標割合 %（平均±SD）']]+barriers))
    lines.append('これは有限の診断集合と抽出座標での局所診断であり、全空間の障壁や大域最適性を証明するものではない。')
    lines.extend(['','正解率はstayを含む最良単独行動から1e-5以内。相互作用は集合Δ−単独Δの和であり、摂動対のR_intではない。集合の全組合せ最適化やdamage-adjusted Stage A正式合格を宣言するものではない。',
    '', '## 10. 学習則について言えること・残る問題',
    '同じ三値モデルと固定スケールでSTEが高精度を得られるため、観測されたTDTとの差を三値重みや固定スケールの表現能力不足だけで説明することはできない。',
    '選択モデルの学習50,000例全体の精度・損失を併記し、最適化の停滞と汎化差を区別する。',
    table([['方式','学習精度 %（平均±SD）','学習損失（平均±SD）']]+[[LABELS[k],avg_sd([endpoints[n]['best']['accuracy'] for n in ids],True),avg_sd([endpoints[n]['best']['loss'] for n in ids])] for k,ids in groups.items()]),
    '候補対の損失差は、多数の離散摂動とmini-batch誤差が混ざった1個の値である。測定数とbatchを増やした比較は、この判断信号の質が制約になっているという解釈と整合する。',
    '実数票・回帰・直接辺測定・スケール調整の比較は要因診断である。経路、候補数、追加評価費も変わるため、単一要因の因果効果や方式全体の優位を断定しない。',
    'Sは損失差の大きさに追従し、発火は相対的な支持で決まる。絶対改善が小さくなっても更新が続く可能性がある。高精度解からの診断とOracleの集合Δを、この仮説の観測根拠として読む。',
    '単独辺の即時改善を選んでも、多重更新の干渉、標本誤差、離散的な局所解、更新できる座標数の制約は残る。頭打ちを大域収束や理論的精度上限とは呼ばない。',
    '', '## 11. 計算費と監査',
    '下表は各最終runの祖先経路を含む学習候補/forward例評価数。STEの逆伝播費は別で、forwardだけを比べて総FLOPs同等とはしない。validation、Oracle、GPU Graphのウォームアップはこの学習例評価数に含めない。'])
    lines.append(table([['方式','平均学習forward例評価','平均学習ループ秒']]+[[LABELS[k],f'{st.mean(lookup[n]["lineage_train_forward_examples"] for n in ids):,.0f}',f'{st.mean(lookup[n]["lineage_seconds"] for n in ids):.1f}'] for k,ids in groups.items()]))
    lines.extend(['E28-floor-default対照と当時のキューrunは一時的に同一GPUで並行実行した。関係runの経過秒を単独実行の速度と解釈しない。論理forward/例評価数は並行性によらず個別に計上した。',
    '学習ループ秒はvalidation・保存を含み、データ読込とGraph捕捉を除く。同じ到達損失のFLOPs、電力、HBM帯域、分散通信を測った比較ではない。',
    '検査：固定スケールSTE/TDTの通常forward一致、STE上流勾配の恒等性、元select_actionsとの400ケース一致、元accumulateとの24ケースの各票一致（保持・飽和を含む）、GPU Graph/eagerの候補損失一致。',
    '全更新で三値制約を実行時検査した。通常TDT・隣接直接辺方式は±1遷移、明示したfull-state拡張だけは±2の反転も許可する。最終監査では全完了runの最良checkpointを読み直し、validation損失・精度を再現した。全区間の履歴を事後再構成するE21/E22と同一の監査を行ったという意味ではない。',
    '候補BMMと通常逐次F.linearはA8丸め境界で完全一致しない。初期検査の最大損失差は0.0003848075866699219。候補エンジン内のGraph/eagerは一致し、guardと独立Oracleは逐次F.linearを使用する。この数値差を0と報告しない。',
    'GPUはRTX 5060 Ti、FP32 IEEE、TF32無効。実行時assertや数値一致は統計的な有益性・最適性の証明ではない。',
    '', '## 12. 完了範囲・成果物',
    table([['実験','完了run記録数']]+[[e,sum(r['experiment']==e for r in rows)] for e in sorted({r['experiment'] for r in rows})]),
    '継続phaseも1つのrun記録として数える。run数は独立seed数ではない。各最終群は3seedであり、探索seed0は再利用である。',
    f'全完了runの学習側forward例評価合計は{sum(read(ROOT/"runs"/r["id"]/"summary.json").get("train_forward_examples",0) for r in rows):,}。選ばれなかった探索・診断runも含む。逆伝播、validation、Oracle、test、ウォームアップは別枠であり、この値を総FLOPsとは呼ばない。',
    '成果物：tdt_mnist/results/e23-e30-v59-20260915/。all_runs.csv、各runのconfig/metrics/summary、best.pt、last.pt、final_selection.json、plateau/、diagnostics/、E30-checkpoint-audit.jsonを参照。',
    'screening.pngは初期探索、extensions.pngは12,000区間延長、final_comparison.pngは最終test、final_learning_curves.pngは最終経路。',
    '', '## 付録A：最終モデルの個別結果'])
    lines.append(table([['群','run','seed','選択区間/epoch','validation %','test %','test損失']]+[[LABELS[k],n,lookup[n]['seed'],lookup[n]['best_step'],f'{100*lookup[n]["validation_accuracy"]:.3f}',f'{100*lookup[n]["test_accuracy"]:.3f}',f'{lookup[n]["test_loss"]:.6f}'] for k,ids in groups.items() for n in ids]))
    lines.extend(['','## 付録B：v5.8全文（歴史的原記録）',''])
    document='\n'.join(lines)+(HERE.parent/'doc/TDT-v5.8_離散状態遷移学習理論.txt').read_text()
    dest=HERE.parent/'doc/TDT-v5.9_離散状態遷移学習理論.txt';dest.write_text(document)
    fig,ax=plt.subplots(figsize=(8,4));keys=list(groups)
    ax.errorbar(range(len(keys)),[metrics[k]['test_accuracy']*100 for k in keys],yerr=[st.stdev(lookup[n]['test_accuracy']*100 for n in groups[k]) for k in keys],fmt='o',capsize=5,markersize=7)
    plot_labels={'current':'Current C8','improved':'Best forward-only','adjacent_improved':'Adjacent extension','ste_fixed':'STE fixed','ste_dynamic':'STE dynamic'}
    ax.set_xticks(range(len(keys)),[plot_labels[k] for k in keys],rotation=12)
    ax.set_ylabel('Test accuracy (%)');ax.set_ylim(max(0,min(metrics[k]['test_accuracy']*100 for k in keys)-2),100);ax.set_title('99,954 ternary weights / 16 linear layers; mean ± sample SD')
    ax.grid(axis='y',alpha=.3);fig.tight_layout();fig.savefig(ROOT/'final_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for k in ['current','improved']:
        for name in groups[k]:
            data=curve(name);label=k+' seed'+str(lookup[name]['seed'])
            axes[0].plot([r['step'] for r in data],[r['accuracy']*100 for r in data],label=label)
            axes[1].plot([r['step'] for r in data],[r['loss'] for r in data],label=label)
    axes[0].axhline(st.mean(lookup[n]['validation_accuracy']*100 for n in groups[ref]),color='gray',linestyle='--',label='STE validation reference')
    axes[1].axhline(metrics[ref]['validation_loss'],color='gray',linestyle='--',label='STE validation reference')
    axes[0].set_ylabel('Validation accuracy (%)');axes[1].set_ylabel('Validation cross entropy')
    for ax in axes:ax.set_xlabel('TDT intervals');ax.grid(alpha=.3)
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(ROOT/'final_learning_curves.png',dpi=180);plt.close(fig)
    manifest={str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [dest,*HERE.glob('*v59.py'),HERE/'E23_E30_V59_PROTOCOL.md',ROOT/'all_runs.csv',ROOT/'final_selection.json',ROOT/'E30-checkpoint-audit.json']}
    dump(ROOT/'publication_sha256.json',manifest)
    (ROOT/'README.md').write_text('# TDT-v5.9 実験記録\n\n全実験・最終test・独立監査が完了。本文は doc/TDT-v5.9_離散状態遷移学習理論.txt。\n\n最終選択は final_selection.json、個別結果は all_runs.csv、頭打ち判定は plateau/、独立診断は diagnostics/。\nE29は探索seed0を再利用しseed1/2を追加。run数は独立seed数ではありません。\n')
    archive=HERE.parent/'doc/TDT-v5.9_実験データ.zip'
    selected={ROOT/'runs'/n/'best.pt' for ids in groups.values() for n in ids}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in ROOT.rglob('*'):
            if p.is_file() and (p.suffix in ['.json','.csv','.md','.py','.png','.npz'] or p in selected):z.write(p,p.relative_to(HERE.parent))
        base_sources=[HERE/name for name in read(ROOT/'base_sources.json')]
        for p in [dest,*HERE.glob('*v59.py'),HERE/'E23_E30_V59_PROTOCOL.md',*base_sources]:z.write(p,p.relative_to(HERE.parent))
    print(dest);print(archive)

if __name__=='__main__':main()
