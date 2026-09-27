"""Interpret the frozen E145 diagnostic without changing score definitions."""
from pathlib import Path
import shutil
import diagnose_v60_e145 as e
r=e.R;s=e.read(r/'summary.json');assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed']
lines=['','## 結果の解釈','','2つの相殺補正指標はいずれも事前の学習比較候補基準を満たさなかった。同じtrain純増なら相殺の少ない変更を優先すると検証へ安定に移る、という仮説は今回の診断では支持されない。','','|指標|主形状の同一候補選択変更数/144|主形状の同一候補選択差pp|別形状差pp|E144対照の同数フィルタ差pp（主/別）|','|---|---:|---:|---:|---|']
for a in s['comparisons']:
 p=a['shapes']['256'];q=a['shapes']['8192'];lines.append(f"|{a['policy']}|{p['same_state']['changed']}/144|{p['same_state']['mean_validation_pp']:+.6f}|{q['same_state']['mean_validation_pp']:+.6f}|{p['full_guard']['mean_validation_pp']:+.6f}/{q['full_guard']['mean_validation_pp']:+.6f}|")
lines+=['','同一step比較で選択が変わるのは少数で、主形状ではnormalizedが5場面・purityが8場面。どちらも主形状では平均検証差が負、別形状では微小な正。形状をまたぐ安定した改善ではない。E144 full_guard採択51件の同数フィルタでも主形状は負で、別形状で符号が変わる。ここでのppは仮想候補の検証差を平均した値で、学習後の終端精度差ではない。','','runと整数Gを揃えて−F（相殺の少なさ）と検証差の関係を見ると、主形状のE144 full_guardは相関−.049（対象34候補）、quarters_guardは−.168（対象8候補）。小さい/負の相関であり、相殺の少なさが検証改善を説明する明確な根拠にはならない。層内の候補依存や少数例があるため、逆に相殺が多いほど良いと結論する結果でもない。','','採否を厳しくする・相殺を減らすだけでは、検証に移る変更を安定に識別できていない。新規学習・最終採用・長期移行は行わず、今回の指標を結果に合わせて閾値調整しない。候補生成側の問題と区別しながら次の仮説を検討する。']
body='\n'.join(lines)+'\n'
for p in [e.REPORT,r/'README.md']:p.write_text(p.read_text()+body)
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()})
p=Path('tdt_mnist/RESEARCH_STATUS_20260924.md');p.write_text('''## 最新状態：E145 分類遷移の相殺と候補順位の診断完了（支持なし）

2026-09-26、E142選択414/初回16試行全候補864、E144採択77件を保存予測から再集計（重複パネルを合算しない）。G=WC-CW、F=WC+CW。G対G/sqrt(F)・G/Fを固定比較、新規学習/推論なし。

E142同一step144状態の主形状選択変更はnormalized5/purity8、平均検証差−.000139/−.000972pp。別形状はいずれも+.000833pp。E144 full_guard採択の同数上位半数比較は主−.005444/−.004611pp、別+.006500/+.000444pp。両形状・親間で安定せず両指標とも学習比較候補基準未達。これらは仮想候補差で新学習の終端精度ではない。

同run・同整数Gで−Fと検証差の層内相関はE144 full_guard主−.049（34件）、quarters主−.168（8件）。相殺の少なさが汎化を予測する仮説を支持せず、逆方向の採用根拠にもならない。閾値調整/最終採用/長期なし。次実験未登録。

FINAL_STATUS complete、INTEGRITY_AUDIT passed、全WC/CW再集計・入力/ソースhash・E144コード終端/望遠和・別実装順位・同数比較・ZIP/SHA通過。報告 doc/TDT-v6.0_E145_分類遷移の相殺と候補順位.md、一次 results/e145-v60-20260926/、図PNG/PDF/CSV保存。test/diagnostic未使用。完了結果をユーザーに報告、再起動しない。E137〜E145未コミット。

'''+p.read_text())
p=Path('doc/tdt-v6-paper/README.md');p.write_text(p.read_text()+'\nE145完了：正解化/誤分類化の相殺を補正するG/sqrt(F)、G/Fはいずれも診断基準未達。同一候補選択の主形状差は−.000139/−.000972pp、E144対照採択の同数比較は−.005444/−.004611pp、別形状では符号が変わり安定改善なし。相殺の少なさの予測力は支持されず。新規学習/推論/testなし、全監査/ZIP通過。[E145報告](../TDT-v6.0_E145_分類遷移の相殺と候補順位.md)。\n')
e.archive();print('E145 interpretation saved; archive verified',flush=True)
