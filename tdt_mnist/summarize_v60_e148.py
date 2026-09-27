"""Finalize E148 interpretation and research index after verified experiment completion."""
from pathlib import Path
import shutil
import numpy as np
import train_v60_e148 as e
r=e.R
assert e.read(r/'FINAL_STATUS.json')['status']=='complete'
assert e.read(r/'INTEGRITY_AUDIT.json')['passed']
s=e.read(r/'summary.json');a=s['comparisons'][0];agg=e.read(r/'aggregate.json')
fixed={k:None if any(d[k] is None for d in a['differences']) else float(np.mean([d[k] for d in a['differences']])) for k in ['step16_pp','step32_pp']}
totals={k:sum(v[k] for v in agg['control_same_candidates_filter']) for k in ['accepted','would_remove','remove_validation_improve','remove_validation_equal','remove_validation_worse','removed_validation_gain']}
e.dump(r/'interpretation.json',dict(fixed_attempt_mean_pp=fixed,control_filter_totals=totals,confirmation_candidate=a['confirmation_candidate'],next_experiment_started=False))
lines=['','## 結果の解釈と過去実験との差','','固定16試行の平均差 '+('未到達' if fixed['step16_pp'] is None else f"{fixed['step16_pp']:+.4f}pp")+'、固定32試行の平均差 '+('未到達' if fixed['step32_pp'] is None else f"{fixed['step32_pp']:+.4f}pp")+'。',f"対照採択{totals['accepted']}件のうち追加条件で除外されるのは{totals['would_remove']}件。その検証改善/同数/悪化は{totals['remove_validation_improve']}/{totals['remove_validation_equal']}/{totals['remove_validation_worse']}、検証正解差合計は{totals['removed_validation_gain']:+d}例。これは同一候補への記述比較で、実際に除外した場合の終端差ではない。"]
if not a['confirmation_candidate']:
 lines += ['', '事前確認基準未達。数値形状に対するtrain採否の安定性と、未知例に対する精度改善は別の問題として扱う。追加条件だけを長期実験へ進める根拠は得られていない。', '', '次の候補生成実験案では、変換強度を1 original pixel・上下左右4方向・提案batchの半数だけに固定し、元28×28上で黒paddingしてから既存9×10平均poolと正規化を行う。残り半数は元入力を厳密維持し、選択Sとguard全trainは元画像のみ。方向乱数は学習抽出と分離する。提案目的CE・統計carry共通、通常全train精度guardへ戻して2方式を比較する。元画像のtrain適合を保ちつつ、候補の方向だけを変換に頑健なものへ寄せられるかを測る。', '', '過去E54はSiLUの別親、9×10 pooling後のbilinear移動、全件厳密提案と拡張画像上のCE採否、CE-best主判定で未達（終端97.20%親から96.86/96.14%）。今回の次案はReLU後半感度生成で提案Pだけ変換し、未変換の精度採否を維持する点が異なる。E54の失敗を踏まえた狭い再検証であり、拡張一般が未試行とは扱わない。次案は未実行。']
else:
 lines += ['', '短期確認候補基準を通過。ただし既使用3親の探索結果のため最終採用ではない。次は抽出順を変えた対応比較で再現確認する。まだ開始していない。']
body='\n'.join(lines)+'\n'
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E148_推論形状に頑健な精度採否.md']:
 assert '## 結果の解釈と過去実験との差' not in p.read_text()
 p.write_text(p.read_text()+body)
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name)
e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()})
e.archive()
diffs='/'.join(f"{d['accuracy_pp']:+.3f}" for d in a['differences'])
status=f"## 最新状態：E148 推論形状に頑健な全train精度採否完了\n\n2026-09-26、3親×2方式各60秒、6run完了。dual対primary終端差{diffs}pp、平均{a['mean_accuracy_pp']:+.4f}（別形状{a['mean_alternate_pp']:+.4f}）pp、確認基準{'通過' if a['confirmation_candidate'] else '未達'}。固定16/32試行平均差{fixed}。\n\n"
for v in agg['aggregate']:
 status+=f"{v['mode']}：試行{v['steps']}、採択{v['accepted']}、検証改善/同数/悪化{v['validation_improve']}/{v['validation_equal']}/{v['validation_worse']}、別形状train悪化{v['alternate_train_worse']}。\n"
status+=f"\n同一対照採択候補の追加条件除外{totals}。軌跡を変えた実学習と混同しない。\n\nFINAL_STATUS complete、INTEGRITY_AUDIT passed、全checkpoint/EMA/CPU候補/両形状train採否/全採択検証/終端再測定/望遠和/入力ソースhash/ZIP通過。検証採否/test/最終採用/長期なし。報告 doc/TDT-v6.0_E148_推論形状に頑健な精度採否.md、一次 results/e148-v60-20260926/。完了結果を報告、再起動しない。E137〜E148未コミット。\n\n"
status+=('次は抽出順の再現確認案。' if a['confirmation_candidate'] else '次案E149は提案P半数に元28×28の上下左右1pixel移動、S/Gは元画像の精度判定。E54は提案と採否両方拡張・CE判定で失敗しており、今回は提案だけ変える狭い再確認。')+'次実験未開始。\n\n'
p=e.HERE/'RESEARCH_STATUS_20260924.md';p.write_text(status+p.read_text())
p=e.HERE.parent/'doc/tdt-v6-paper/README.md';p.write_text(p.read_text()+f"\nE148完了：全train精度採否に別推論形状の非悪化を追加。3親各60秒、終端平均差{a['mean_accuracy_pp']:+.4f}pp（別{a['mean_alternate_pp']:+.4f}）、確認基準{'通過' if a['confirmation_candidate'] else '未達'}。全監査/ZIP通過。[E148報告](../TDT-v6.0_E148_推論形状に頑健な精度採否.md)。次実験未開始。\n")
print('E148 reports and research status finalized')
