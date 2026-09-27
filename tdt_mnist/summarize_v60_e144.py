"""Summarize the preregistered E144 replication without pooling E143 discovery."""
from pathlib import Path
import shutil
import train_v60_e144 as e
r=e.R;final=e.read(r/'FINAL_STATUS.json');assert final['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed']
s=e.read(r/'summary.json');d=e.read(r/'decision_diagnostic.json');c=s['comparisons'][0];ds=c['differences'];aggregate=[]
for mode in e.MODES:
 rr=[a for a in d['runs'] if a['mode']==mode];aggregate.append(dict(mode=mode,**{k:sum(a[k] for a in rr) for k in ['selected','accepted','validation_improve','validation_equal','validation_worse','rejected_train_improvement','accepted_alternate_train_worse']},train_gain=sum(a['train_gain'][0] for a in rr),validation_gain=sum(a['validation_gain'][0] for a in rr),steps=sum(a['steps'] for a in s['runs'] if a['mode']==mode)))
counts=dict(improved=sum(x['accuracy_pp']>1e-9 for x in ds),equal=sum(abs(x['accuracy_pp'])<=1e-9 for x in ds),worse=sum(x['accuracy_pp']<-1e-9 for x in ds));fixed={k:float(e.np.mean([x[k] for x in ds])) for k in ['step16_pp','step32_pp']};parentmean=float(e.np.mean([x['parent_pp'] for x in ds]));passed=c['confirmation_candidate'];result='再現基準通過' if passed else '再現基準未達'
e.dump(r/'descriptive_summary.json',dict(aggregate=aggregate,pair_counts=counts,fixed_step_mean=fixed,mean_parent_pp=parentmean,discovery_pooled=False));src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()})
diff=' / '.join(f"{x['accuracy_pp']:+.3f}" for x in ds)
body=f'''\n## 再現確認の結論

追加6組の対照比は {diff} pp。{counts['improved']}改善・{counts['equal']}同数・{counts['worse']}悪化、平均{c['mean_accuracy_pp']:+.4f}pp、別形状{c['mean_alternate_pp']:+.4f}pp。4分割条件の親比平均は{parentmean:+.4f}pp。判定は**{result}**。

E143発見時の平均+.080ppは別扱い。今回の追加結果と混ぜて再現判定を変えない。固定16/32試行の対照比は平均{fixed['step16_pp']:+.4f}/{fixed['step32_pp']:+.4f}pp。これらも主判定を置き換えない。

|方式|採択|検証改善/同数/悪化|検証悪化率|棄却train改善|総試行|train正解差合計|検証正解差合計|
|---|---:|---|---:|---:|---:|---:|---:|
'''
for a in aggregate:body+=f"|{a['mode']}|{a['accepted']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|{100*a['validation_worse']/a['accepted']:.1f}%|{a['rejected_train_improvement']}|{a['steps']}|{a['train_gain']:+d}|{a['validation_gain']:+d}|\n"
body+='\nE143では検証悪化率が対照11/24（45.8%）から4分割3/16（18.8%）へ低下したが、E144は対照21/51（41.2%）、4分割11/26（42.3%）で低下しなかった。採択数は51→26に減り、train改善候補72件を棄却したものの、検証に移る更新の質を安定に改善したとはいえない。\n'
body+='\n採択後の検証悪化率は異なる学習軌跡での記述値で、分割条件だけの因果効果ではない。各親で2反復しており6独立初期化ではなく、検証5000例も既使用。抽出順と分割の同時変更なので個別要因の寄与は未同定。最終採用・追加長期は行わない。\n'
if not passed:body+='\nE143の短期改善は、新しい抽出順と分割に対して事前に定めた安定性を示せなかった。改善傾向の有無と、全組非悪化を含む再現基準の達成は分けて扱う。\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E144_4分割採否の抽出順分割再現性.md']:p.write_text(p.read_text()+body)
status=f'''## 最新状態：E144 抽出順・分割再現確認完了（{result}）

2026-09-26、元親3×新抽出順/分割2組×2方式各60秒の12run完了。差pp {diff}、{counts['improved']}改善/{counts['equal']}同数/{counts['worse']}悪化、平均{c['mean_accuracy_pp']:+.4f}（別{c['mean_alternate_pp']:+.4f}）。親比平均{parentmean:+.4f}pp。固定16/32試行差{fixed['step16_pp']:+.4f}/{fixed['step32_pp']:+.4f}。E143発見+.080ppとは別集計。6独立初期化ではない。

'''
for a in aggregate:status+=f"{a['mode']}採択{a['accepted']}、検証改善/同数/悪化{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}、棄却train改善{a['rejected_train_improvement']}、train正解差合計{a['train_gain']:+d}/検証{a['validation_gain']:+d}。\n"
status+='\nFINAL_STATUS complete、INTEGRITY_AUDIT passed、全checkpoint/EMA/候補/採否/全選択train両形状群別/全採択検証両形状/望遠和/分割/ソース入力hash/規則AST一致/ZIP検証通過。検証採否/test/diagnostic/最終採用/長期開始なし。完了結果を報告、重複起動しない。次実験未登録。\n\n報告 doc/TDT-v6.0_E144_4分割採否の抽出順分割再現性.md、一次 results/e144-v60-20260926/。E137〜E144未コミット。\n\n'
p=Path('tdt_mnist/RESEARCH_STATUS_20260924.md');p.write_text(status+p.read_text())
p=Path('doc/tdt-v6-paper/README.md');p.write_text(p.read_text()+f"\nE144完了：追加6組の4分割条件は{counts['improved']}改善・{counts['equal']}同数・{counts['worse']}悪化、平均{c['mean_accuracy_pp']:+.4f}pp（別形状{c['mean_alternate_pp']:+.4f}）、{result}。E143発見結果は別集計。全監査/ZIP検証通過、test/最終採用/長期なし。[E144報告](../TDT-v6.0_E144_4分割採否の抽出順分割再現性.md)。\n")
e.archive()
