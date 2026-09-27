"""Paired candidate-level description after completion of the frozen E150 experiment."""
from pathlib import Path
import shutil
import numpy as np
import diagnose_v60_e150 as e
r=e.R
assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed']
s=e.read(r/'summary.json');us=[e.read(p) for p in sorted((r/'units').glob('*/result.json'))];details=[]
for stage in e.STAGES:
 stage_units=[u for u in us if u['stage']==stage];pairs=[]
 for u in stage_units:
  for slot in range(6):
   a=next(p for p in u['pairs'] if p['mode']=='original_rerun' and p['slot']==slot);b=next(p for p in u['pairs'] if p['mode']=='conditional' and p['slot']==slot)
   pairs.append(dict(seed=u['seed'],layer=u['layer'],slot=slot,changed=a['B']!=b['B'],ce_difference={shape:b['train']['AB'][shape]['ce_delta']-a['train']['AB'][shape]['ce_delta'] for shape in ['256','8192']},train_difference={shape:b['train']['AB'][shape]['correct_gain']-a['train']['AB'][shape]['correct_gain'] for shape in ['256','8192']},control_gain={shape:a['train']['AB'][shape]['correct_gain'] for shape in ['256','8192']},conditional_gain={shape:b['train']['AB'][shape]['correct_gain'] for shape in ['256','8192']}))
 effects=[a for u in stage_units for a in u['conditional_effects']]
 row=dict(stage=stage,pairs=len(pairs),changed=sum(a['changed'] for a in pairs),ce_better=sum(a['ce_difference']['256'] < -1e-7 for a in pairs),ce_worse=sum(a['ce_difference']['256'] > 1e-7 for a in pairs),ce_better_accuracy_worse=sum(a['ce_difference']['256'] < -1e-7 and a['train_difference']['256']<0 for a in pairs),primary_better=sum(a['train_difference']['256']>0 for a in pairs),primary_equal=sum(a['train_difference']['256']==0 for a in pairs),primary_worse=sum(a['train_difference']['256']<0 for a in pairs),robust_better=sum(all(a['train_difference'][b]>0 for b in ['256','8192']) for a in pairs),robust_worse=sum(all(a['train_difference'][b]<0 for b in ['256','8192']) for a in pairs),median_gradient_relative_change=float(np.median([a['gradient_relative_change'] for a in effects])),median_score_relative_change=float(np.median([a['score_relative_change'] for a in effects])),details=pairs)
 details.append(row)
e.dump(r/'paired_candidate_diagnostic.json',dict(stages=details,validation_used=False))
lines=['','## 同じ第1変更Aを使った候補単位の比較','','|段階|B変更数/72|同時変更のtrain主形状 正解差が対照より改善/同数/悪化|両形状で対照より改善/悪化|raw相対変化の中央値|RMS score相対変化の中央値|','|---|---:|---|---|---:|---:|']
for a in details:lines.append(f"|{a['stage']}|{a['changed']}/72|{a['primary_better']}/{a['primary_equal']}/{a['primary_worse']}|{a['robust_better']}/{a['robust_worse']}|{a['median_gradient_relative_change']:.6f}|{a['median_score_relative_change']:.6f}|")
lines+=['','|段階|対照よりCE改善候補|対照よりCE悪化候補|CE改善でも正解数悪化|','|---|---:|---:|---:|']
for a in details:lines.append(f"|{a['stage']}|{a['ce_better']}|{a['ce_worse']}|{a['ce_better_accuracy_worse']}|")
lines+=['','CE差は全train主形状で±1e-7を同等域とした補助記述。候補採否や事前基準には使わない。','同一A・同一Rの比較。第2変更は同じ重複回避規則を使うが、先行候補集合の違いもB選択へ影響し得る。候補単位の評価と、6候補からtrain精度で選んだ結果を分けて読む。初期の感度変化が大きくても、学習済みモデルに同じ効果があるとは限らない。RMS score変化にはEMA平滑化と座標別正規化の両方が関わり、この比較だけで原因を一つに特定しない。']
if s['learning_candidate'] is None:
 lines+=['','## 解釈と次の実験案（未開始）','','仮変更後の感度変化と第2座標の選択変更は生じた。しかし30秒のtrain改善は検証改善に直結せず、中期はtrain/検証とも対照より悪化、後期はtrain悪化と検証改善が併存した。候補が変化しないことが主因とは言えず、train候補順位と汎化を分ける必要がある。固定状態の12仮変更を合計した値であり、学習の終端精度として優劣を断定しない。事前機構基準未達につき追加学習へは移行しない。','','次案E151：仮変更A後の同じ第2候補集合について、条件付き感度/RMS順位と実際の合法な三値1段階変更後の精度順位を対応比較する。元状態感度上位と条件付き感度上位から結果を見る前に固定した同数の小さな候補集合を作り、全候補のB単独/ABを同じ評価例で測る。微小摂動＋EMAの順位が、有限幅の三値更新の正解数順位を表しているかを調べる。CEは別集計し、精度改善を主にする。','','第2測定用R上の実変更評価と全train上の評価を分け、感度代理・有限変更のずれとbatchのずれを区別する。実測順位で改善候補が得られる場合は追加forward費用も計上して学習比較へ進める。実測しても候補がなければ候補集合の問題、trainでは改善しても検証へ移らなければ汎化の問題として扱う。画像変換・backprop・STEを加えない。過去E126の単独変更CE再順位付けとは、A仮変更後のBを精度で対応評価する点が異なる。次案は未実行。']
body='\n'.join(lines)+'\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E150_条件付き2座標候補生成.md']:
 assert '## 同じ第1変更Aを使った候補単位の比較' not in p.read_text();p.write_text(p.read_text()+body)
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()});e.archive()
status='## 最新状態：E150 条件付き2座標候補生成の固定状態診断完了\n\n3系列×未学習/30秒/900秒/3600秒×層0/3/8/15=48状態、2方式各6固有候補、576ペア。元状態再測定対照と仮変更後再測定を同じP/R・復元統計・測定回数で比較。\n\n'
for d in s['stage_differences']:status+=f"{d['stage']}：B変更{d['partner_changes']}/72、train選択正解差の対照比主/別{d['train_256_difference']:+d}/{d['train_8192_difference']:+d}、検証同{d['validation_256_difference']:+d}/{d['validation_8192_difference']:+d}。各段階12固定状態の合計で、終端精度ではない。\n"
status+=f"\n事前機構確認基準{s['mechanism_gate']}、学習比較候補{s['learning_candidate']}。検証で方式を選んでいない。FINAL_STATUS complete、INTEGRITY_AUDIT passed、全分岐graph/eager・CPU EMA/t・候補独立列挙・R再生成・6固有候補・2隣接変更・親/scale不変・例別再集計・選択・hash・ZIP通過。画像変換/逆伝播/STE/潜在重み/test/実学習なし。\n\n報告doc/TDT-v6.0_E150_条件付き2座標候補生成.md、一次results/e150-v60-20260926/。E150診断を重複実行しない。E137〜E150未コミット。次の実学習は未開始。\n\n"
status+=('次案E151：仮変更A後の固定B集合で、条件付き感度/RMS順位と実際の合法三値変更の精度順位を比較。Rと全trainを分け、代理/有限変更差とbatch差を診断。E126は単独CE順位で別。未実行。\n\n' if s['learning_candidate'] is None else '')
p=e.HERE/'RESEARCH_STATUS_20260924.md';p.write_text(status+p.read_text());p=e.HERE.parent/'doc/tdt-v6-paper/README.md';p.write_text(p.read_text()+f"\nE150固定状態診断完了：条件付き2座標生成、4段階48状態・576ペア。学習候補={s['learning_candidate']}。全監査/ZIP通過。[E150報告](../TDT-v6.0_E150_条件付き2座標候補生成.md)。実学習未開始。\n")
print('E150 paired analysis and status finalized')
