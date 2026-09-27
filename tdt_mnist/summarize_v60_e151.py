"""Separate finite-update CE mismatch, objective ranking and sample ranking."""
from pathlib import Path
import shutil
import numpy as np
import diagnose_v60_e151 as e
r=e.R
assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed']
s=e.read(r/'summary.json');units=[e.read(p) for p in sorted((r/'units').glob('*/result.json'))];diagnostics=[]
for stage in e.STAGES:
 aa=[a for u in units if u['stage']==stage for a in u['anchors']];cs=[p for a in aa for p in a['candidates']];neg=[p for p in cs if p['predicted']['conditional_raw']<0]
 d=dict(stage=stage,anchors=len(aa),candidates=len(cs),raw_negative=len(neg),raw_negative_but_finite_direct_ce_worse=sum(p['finite_direct_ce']>1e-7 for p in neg),raw_negative_but_finite_direct_ce_better=sum(p['finite_direct_ce'] < -1e-7 for p in neg))
 for rule in ['original_score','conditional_score','conditional_raw']:
  gaps=[a['candidates'][a['indices']['256'][rule]]['r']['256']['loss']-min(p['r']['256']['loss'] for p in a['candidates']) for a in aa]
  d[rule+'_r_ce_regret_mean']=float(np.mean(gaps));d[rule+'_r_ce_nonbest']=sum(x>1e-7 for x in gaps)
 d['r_ce_r_accuracy_error_regret']=sum(a['candidates'][a['indices']['256']['r_ce']]['r']['256']['errors']-min(p['r']['256']['errors'] for p in a['candidates']) for a in aa)
 diagnostics.append(d)
aggregate=[]
for rule in e.RULES:
 rr=[a for a in s['rows'] if a['rule']==rule and a['stage']!='initial'];a={k:sum(x[k] for x in rr) for k in rr[0] if k not in ['stage','rule']};aggregate.append(dict(rule=rule,**a))
by_seed=[]
for seed in range(3):
 aa=[a for u in units if u['seed']==seed and u['stage']!='initial' for a in u['anchors']]
 for rule in e.RULES:
  row=dict(seed=seed,rule=rule,anchors=len(aa))
  for split in ['train','validation']:
   for shape in ['256','8192']:
    row[f'{split}_{shape}_gain']=sum(a['picks'][rule][split][shape]['correct_gain'] for a in aa)
    row[f'{split}_{shape}_vs_conditional_score']=sum(a['picks'][rule][split][shape]['correct_gain']-a['picks']['conditional_score'][split][shape]['correct_gain'] for a in aa)
  by_seed.append(row)
e.dump(r/'decomposition.json',dict(finite_and_ce_diagnostics=diagnostics,trained_stages_aggregate=aggregate,trained_by_seed=by_seed,independent_causal_decomposition=False))
lines=['','## 学習済み3段階の集計（未学習を除外）','','|順位|採択/216|改善機会取り逃し 主/別|train正解差合計 主/別|検証正解差合計 主/別|採択の検証改善/同数/悪化|','|---|---:|---|---|---|---|']
for a in aggregate:lines.append(f"|{a['rule']}|{a['accepted']}|{a['missed_256']}/{a['missed_8192']}|{a['train_256_gain']:+d}/{a['train_8192_gain']:+d}|{a['validation_256_gain']:+d}/{a['validation_8192_gain']:+d}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|")
lines+=['','学習済み3段階の固定A合計216個。train50000例と検証5000例は母数が異なる。合計を最終精度や連続学習の増分と解釈しない。未学習段階は別表のまま保持。','','## 生感度と有限変更CEの符号','','|段階|生感度がCE減少を予測|実変更の直接R CEが悪化|実変更の直接R CEが改善|','|---|---:|---:|---:|']
for d in diagnostics:lines.append(f"|{d['stage']}|{d['raw_negative']}|{d['raw_negative_but_finite_direct_ce_worse']}|{d['raw_negative_but_finite_direct_ce_better']}|")
lines+=['','生感度の予測はg_B×合法変更方向、実変更はCE(A+B)−CE(A)を同じRの通常forwardで測る。±1e-7を同等域とする。予測と実測の差には有限幅、量子化、感度の安定suffix代理と通常forwardの差が含まれ、曲率だけに帰属しない。Rの再抽出はしていない。','','|段階|条件付きRMSがR実測CE最良を逃す状態/72|生感度がR実測CE最良を逃す状態/72|R実測CE選択のR誤分類数後悔量合計|','|---|---:|---:|---:|']
for d in diagnostics:lines.append(f"|{d['stage']}|{d['conditional_score_r_ce_nonbest']}|{d['conditional_raw_r_ce_nonbest']}|{d['r_ce_r_accuracy_error_regret']}|")
lines+=['','CE最良を逃す判定は同じ候補集合の最小CEより1e-7超高いこと。誤分類数後悔量はCE最小候補の誤分類数−精度最大候補の誤分類数。全train予測のR部分集合を用い、指標以外の推論形状は固定した。選択が変わること自体を改善とはしない。']
lines+=['','## 親系列別の比較（学習済み3段階）','','|親|順位|対conditional_scoreのtrain正解差 主/別|対conditional_scoreの検証正解差 主/別|','|---:|---|---|---|']
for a in by_seed:
 if a['rule'] in ['r_accuracy','r_accuracy_direct','train_accuracy']:lines.append(f"|{a['seed']}|{a['rule']}|{a['train_256_vs_conditional_score']:+d}/{a['train_8192_vs_conditional_score']:+d}|{a['validation_256_vs_conditional_score']:+d}/{a['validation_8192_vs_conditional_score']:+d}|")
ar={a['rule']:a for a in aggregate};available=sum(a['primary_available'] for a in s['availability'] if a['stage']!='initial')
lines+=['','## 解釈と次の実験案（未開始）','',f"学習済み216固定Aのうち、集合内に全train改善候補があるのは{available}状態。取り逃しは条件付きRMS {ar['conditional_score']['missed_256']}、生感度 {ar['conditional_raw']['missed_256']}、R実測CE {ar['r_ce']['missed_256']}、R実測精度 {ar['r_accuracy']['missed_256']}、全train精度 {ar['train_accuracy']['missed_256']}。統計/代理順位を変えるだけでは全て解消せず、実変更の精度順位が追加の改善機会を拾う。一方、Rと全trainの差も残る。",'',f"主形状の検証正解差合計はRMS {ar['conditional_score']['validation_256_gain']:+d}、生感度 {ar['conditional_raw']['validation_256_gain']:+d}、R実測精度 {ar['r_accuracy']['validation_256_gain']:+d}。生感度と実測精度の差だけで同等性を主張しないが、追加forward費用のない順位変更も学習比較の対照に残す理由になる。各規則に検証悪化の採択が残り、汎化の問題は解消していない。",'', '次案E152：同じ候補集合について、条件付きRMS順位・条件付き生感度順位・Rの実測精度再順位付けを、追加費用込みの短期連続学習で比較する。仮変更後の感度測定、候補数、入力処理、統計復元、全train精度guardを共通化し、順位規則だけを変える。実測方式の4候補forward費用も時計内に含める。Rの実装は直接forwardとし、診断用の全train予測抽出を無料計算として持ち込まない。', '', '30/900/3600秒状態からの結果を分け、固定時間の終端検証精度を主判定、固定試行数を副比較とする。検証値を学習中の採否に使わない。RMS履歴を捨てる変更は第2候補順位のみに限定し、全学習統計resetと混同しない。画像変換/逆伝播/STEを加えない。追加評価の精度上の利点が費用を上回るか、連続する更新でも保たれるかを測る。具体的予算/実行プロトコルは開始前に固定し、現時点ではE152未開始。']
body='\n'.join(lines)+'\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E151_条件付き感度と有限変更の順位.md']:
 assert '## 学習済み3段階の集計（未学習を除外）' not in p.read_text();p.write_text(p.read_text()+body)
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()});e.archive()
status='## 最新状態：E151 条件付き感度と有限変更の順位診断完了\n\nE150の48状態/288固定A、4固有Bずつ1152ペア、7順位を共通全train guardで比較。主Rは同じ全train予測のR該当例、直接Rは副比較。未学習と30/900/3600秒を分けて報告。\n\n学習済み3段階216固定Aの集計：\n'
for a in aggregate:status+=f"{a['rule']} 採択{a['accepted']}、改善取り逃し{a['missed_256']}/{a['missed_8192']}、train正解差{a['train_256_gain']:+d}/{a['train_8192_gain']:+d}、検証正解差{a['validation_256_gain']:+d}/{a['validation_8192_gain']:+d}、検証改善/同数/悪化{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}。\n"
status+='\n固定状態の仮変更集計で終端精度ではない。全train順位は候補集合内の楽観的上限。実測順位の追加forward費用は記録、保存感度再利用を無料の学習法と扱わない。全監査/ZIP通過。実学習/画像変換/backprop/STE/test/最終採用なし。報告doc/TDT-v6.0_E151_条件付き感度と有限変更の順位.md、一次results/e151-v60-20260926/、分解decomposition.json。完了結果を報告、E151を重複実行しない。E137〜E151未コミット。次実験未開始。\n\n'
status+='次案E152：同じ候補集合で条件付きRMS/生感度/R直接実測精度再順位付けを、追加費用込み短期連続学習で比較。30/900/3600秒状態を別集計、終端精度主・固定試行副。第2順位以外の統計は共通。未開始。\n\n'
p=e.HERE/'RESEARCH_STATUS_20260924.md';p.write_text(status+p.read_text());p=e.HERE.parent/'doc/tdt-v6-paper/README.md';p.write_text(p.read_text()+'\nE151完了：条件付き感度と実際の三値変更のCE/精度順位、48状態/288固定A/1152ペア。7順位・共通全train guard、Rを数値形状固定で比較。全監査/ZIP通過。[E151報告](../TDT-v6.0_E151_条件付き感度と有限変更の順位.md)。実学習なし。\n')
print('E151 decomposition and research status finalized')
