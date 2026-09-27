"""Additional descriptive aggregation after the frozen E149 diagnostic."""
from pathlib import Path
import shutil
import diagnose_v60_e149 as e
r=e.R
assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed']
s=e.read(r/'summary.json');us=[e.read(p) for p in sorted((r/'units').glob('*/result.json'))];aggregates=[]
for f in e.FAMILIES:
 rr=[a for a in s['rows'] if a['family']==f];ps=[p for u in us for p in u['pairs'] if p['family']==f];sy=[p for p in ps if p['robust_synergy']]
 totals={k:sum(a[k] for a in rr) for k in rr[0] if k not in ['seed','family']}
 nested_vs={f'{split}_{shape}_vs_nested':sum(u['picks'][f][split][shape]['correct_gain']-u['picks']['nested'][split][shape]['correct_gain'] for u in us) for split in ['train','validation'] for shape in ['256','8192']}
 neutral=sum(all(p['train'][n][b]['correct_gain']==0 for n in ['A','B'] for b in ['256','8192']) for p in sy)
 aggregates.append(dict(family=f,**totals,**nested_vs,robust_synergy_both_singles_neutral=neutral,robust_synergy_with_single_worsening=len(sy)-neutral,mean_selected_train_gain=totals['train_256_gain']/48,mean_selected_validation_gain=totals['validation_256_gain']/48,mean_train_vs_adjacent=totals['train_256_vs_adjacent']/48,mean_alternate_train_vs_adjacent=totals['train_8192_vs_adjacent']/48))
e.dump(r/'aggregate.json',dict(families=aggregates,units=48,diagnostic_only=True))
lines=['','## 全親の集計','','|方式|相互作用改善候補/288|うち単独2個とも両形状で同数|現行nested外のみ改善の状態/48|同数対照よりtrain正解差平均 主/別|','|---|---:|---:|---:|---|']
for a in aggregates:lines.append(f"|{a['family']}|{a['robust_synergy']}|{a['robust_synergy_both_singles_neutral']}|{a['outside_nested_units']}|{a['mean_train_vs_adjacent']:+.4f}/{a['mean_alternate_train_vs_adjacent']:+.4f}|")
lines+=['','|方式|現行nested選択に対するtrain正解差合計 主/別|同じ選択の検証正解差合計 主/別|','|---|---|---|']
for a in aggregates:lines.append(f"|{a['family']}|{a['train_256_vs_nested']:+d}/{a['train_8192_vs_nested']:+d}|{a['validation_256_vs_nested']:+d}/{a['validation_8192_vs_nested']:+d}|")
lines+=['','相互作用改善候補は単独A/Bがともに非改善、同時ABが改善で、主/別推論形状の双方で成立するもの。単独両方が同数の件数は、精度の平坦な領域を1段階移動する経路の候補となる。ただし、その順序で学習したときに次の候補を見つけられる保証ではない。主/別の正解差平均の単位は50000 train例中の正解数/状態。']
if s['learning_candidate'] is None:
 lines+=['','## 次の実験案（未開始）','','E150案：精度が同数の更新を一切許さない採否が、離散探索の経路を閉じていないか調べる。通常の厳密精度改善対照に対し、精度改善はそのまま採用し、精度同数のときだけCEが下がる更新も許す辞書式採否を比較する。候補生成・元データ・統計・時間予算を揃え、選択S/全train guardで規則を対応させる。精度が下がる更新は許さない。CEは同数時の探索方向を決める補助で、手法の採用判断は固定時間の終端検証精度で行う。', '', '候補生成の組合せ数を増やす方法とは分け、精度が平坦な領域を移動する学習則の効果を検証する。画像固有の変換なし。正解数同数でも例別には正解化/誤分類化が相殺し得るため、中立とは全体精度上の意味であり予測不変を意味しない。変化量・同数採択・後続改善機会・ループ/再訪も記録する。実行条件の固定と初期/中期確認の範囲は開始前に定める。今回の診断だけでこの方法の有効性を主張しない。']
body='\n'.join(lines)+'\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E149_三値更新の相互作用診断.md']:
 assert '## 全親の集計' not in p.read_text();p.write_text(p.read_text()+body)
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()});e.archive()
status='## 最新状態：E149 三値2座標相互作用診断完了\n\n3後半親×全16層48状態、3方式各6ペア、合計864ペアの単独A/B・同時ABを全train両形状で評価。画像変換/逆伝播/STE/実学習なし。\n\n'
for a in aggregates:status+=f"{a['family']}：相互作用改善{a['robust_synergy']}/288（単独2個とも同数{a['robust_synergy_both_singles_neutral']}）、現行nested外のみ改善{a['outside_nested_units']}/48、同数対照よりtrain正解差平均{a['mean_train_vs_adjacent']:+.4f}/{a['mean_alternate_train_vs_adjacent']:+.4f}。\n"
status+=f"\n事前機構基準による学習比較候補：{s['learning_candidate']}。後半固定状態の仮想変更で終端精度改善と呼ばない。検証値で方式選択しない。FINAL_STATUS complete、INTEGRITY_AUDIT passed、全単独/同時コード・例別集計・交換三値個数・現行k2同値・選択・hash・ZIP通過。\n\n"
status+=('未達のため短期学習へ移行せず、次案E150は精度同数時だけCE改善更新を許す辞書式採否。終端精度で判定、画像固有変更なし。未開始。' if s['learning_candidate'] is None else '有望方式の費用込み短期学習比較が次に必要。診断のみで採用しない。')+'\n\n報告 doc/TDT-v6.0_E149_三値更新の相互作用診断.md、一次 results/e149-v60-20260926/。E149診断を重複起動しない。E137〜E149未コミット。\n\n'
p=e.HERE/'RESEARCH_STATUS_20260924.md';p.write_text(status+p.read_text());p=e.HERE.parent/'doc/tdt-v6-paper/README.md';p.write_text(p.read_text()+f"\nE149完了：三値2座標変更の単独/同時相互作用、3親×16層×18ペア。事前機構基準の学習候補={s['learning_candidate']}。学習則の診断で画像変換/実学習なし。全監査/ZIP通過。[E149報告](../TDT-v6.0_E149_三値更新の相互作用診断.md)。\n")
print('E149 analysis and status finalized')
