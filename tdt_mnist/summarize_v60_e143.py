"""E143 descriptive summaries and fixed-control-trajectory partition diagnostics."""
from pathlib import Path
import shutil
import train_v60_e143 as e
r=e.R
assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed']
s=e.read(r/'summary.json');d=e.read(r/'decision_diagnostic.json');aggregate=[]
for mode in e.MODES:
 rr=[x for x in d['runs'] if x['mode']==mode];a=dict(mode=mode,**{k:sum(x[k] for x in rr) for k in ['selected','accepted','validation_improve','validation_equal','validation_worse','rejected_train_improvement','accepted_alternate_train_worse']},train_gain=sum(x['train_gain'][0] for x in rr),validation_gain=sum(x['validation_gain'][0] for x in rr),steps=sum(x['steps'] for x in s['runs'] if x['mode']==mode));aggregate.append(a)
control=[]
for seed in range(3):control += [dict(seed=seed,**x) for x in e.read(r/f'runs/s{seed}/full_guard/decision_diagnostic.json') if x['accepted']]
filters=[]
for mode in e.MODES[1:]:
 for keep in [True,False]:
  rr=[]
  for x in control:
   g=x['group_gain'];passed=all(z>=0 for z in ([sum(g[:2]),sum(g[2:])] if mode=='halves_guard' else g))
   if passed==keep:rr.append(x)
  filters.append(dict(mode=mode,passes=keep,n=len(rr),validation_improve=sum(x['validation_gain'][0]>0 for x in rr),validation_equal=sum(x['validation_gain'][0]==0 for x in rr),validation_worse=sum(x['validation_gain'][0]<0 for x in rr),records=[dict(seed=x['seed'],step=x['step']) for x in rr]))
e.dump(r/'descriptive_summary.json',dict(aggregate=aggregate,exploratory_fixed_control_filter=filters,filter_does_not_simulate_new_trajectory=True))
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()})
lines=['','## 結果の解釈','','4分割条件は対照比+.12/+.10/+.02pp、平均+.080pp、別形状+.093ppで全seed改善。各親からも+.04/+.02/+.02pp（平均+.027pp）改善し、事前の短期確認基準を通過した。固定16/32試行でも対照比平均+.027/+.033pp。次の再現確認候補であり、最終採用や長期移行の確定ではない。','','2分割条件は+.08/+.12/−.06pp、平均+.047pp、別形状+.053pp。seed2悪化で基準未達。固定16/32試行差は平均+.013/+.007pp。','','|方式|採択|検証改善/同数/悪化|検証悪化率|棄却したtrain改善|総試行数|train正解差合計|検証正解差合計|','|---|---:|---|---:|---:|---:|---:|---:|']
for a in aggregate:lines.append(f"|{a['mode']}|{a['accepted']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|{100*a['validation_worse']/a['accepted']:.1f}%|{a['rejected_train_improvement']}|{a['steps']}|{a['train_gain']:+d}|{a['validation_gain']:+d}|")
lines+=['','4分割ではtrain正解差の合計が対照+73例から+60例へ小さくなる一方、検証は−8例から+4例へ改善。train改善量の最大化よりも部分集合での非悪化を求める方が、今回の軌跡では検証改善に結びついた。各群の非悪化が未知母集団の汎化を保証したという意味ではない。採択数減少・分岐後の候補差・分割依存が含まれる。','','## 同じ対照候補に条件を当てた追加記述','','対照の採択24候補を固定し、保存済み4群差だけで2/4分割条件を当てた探索的集計。学習を再実行した結果や、新しい軌跡の終端予測ではない。','','|条件|条件通過か|件数|検証改善/同数/悪化|','|---|---|---:|---|']
for a in filters:lines.append(f"|{a['mode']}|{a['passes']}|{a['n']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|")
lines+=['','4分割は対照で検証悪化した11候補中10候補を除外する一方、検証改善8候補中6候補も除外する。誤った更新だけを識別できる規則ではなく、改善機会を減らす費用もある。今後は抽出順と分割の乱数を変え、今回の改善が再現するかを確認するのが妥当。']
body='\n'.join(lines)+'\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E143_train部分集合の非悪化採否.md']:p.write_text(p.read_text()+body)
p=Path('tdt_mnist/RESEARCH_STATUS_20260924.md');p.write_text('''## 最新状態：E143 train部分集合の非悪化採否完了・4分割が短期基準通過

2026-09-26、3親×3方式各60秒の9run完了、FINAL_STATUS complete、INTEGRITY_AUDIT passed、ZIP/SHA検証完了。4分割quarters_guardは対full_guard +.12/+.10/+.02pp、平均+.080（別形状+.093）、親比平均+.027ppで主/別形状双方の事前基準通過。固定16/32試行差も+.027/+.033pp。確認候補で最終採用/長期開始ではない。

2分割halves_guard +.08/+.12/−.06pp、平均+.047（別形状+.053）、seed2悪化で基準未達。採択の検証改善/同数/悪化は対照8/5/11（24件）、2分割8/9/7（24）、4分割6/7/3（16）。4分割はtrain改善候補52件を棄却、総試行380対対照398。train正解差合計は対照+73、4分割+60、検証は−8→+4。異なる軌跡の集計なので悪化率差を純粋なフィルタ効果としない。

探索的な同一対照採択24候補への4分割条件は、悪化11中10を除外するが改善8中6も除外する。固定分割は独立holdoutではない。次は抽出順と分割seedを変えた再現確認が妥当、まだ未登録。test/diagnostic/最終採用/追加長期なし。

報告 doc/TDT-v6.0_E143_train部分集合の非悪化採否.md、一次 results/e143-v60-20260926/、事前計画E143_PARTITION_GUARD_PROTOCOL.md。元親carry/候補/採否/全checkpoint/EMA/群集計/全選択train両形状/全採択検証両形状/望遠和/入力ソースhashを監査。完了結果をユーザーへ報告。再起動しない。E137〜E143未コミット。

'''+p.read_text())
p=Path('doc/tdt-v6-paper/README.md');p.write_text(p.read_text()+'\nE143完了：固定4分割で各群非悪化を求める採否は対照比+.12/+.10/+.02pp、平均+.080pp（別形状+.093）、親比平均+.027ppで短期基準通過。採択の検証悪化は対照11/24→4分割3/16だが、train改善52候補を棄却。2分割は平均+.047ppでもseed2悪化で未達。4分割は次の再現確認候補、最終採用ではない。全監査/ZIP検証通過、test/長期なし。[E143報告](../TDT-v6.0_E143_train部分集合の非悪化採否.md)。\n')
e.archive()
