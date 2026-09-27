"""Refine the next hypothesis using completed E149; does not change gates/results."""
from pathlib import Path
import shutil
import diagnose_v60_e149 as e
r=e.R
s=e.read(r/'summary.json');assert s['learning_candidate'] is None and e.read(r/'INTEGRITY_AUDIT.json')['passed']
a=e.read(r/'aggregate.json')['families'];total=sum(v['robust_synergy'] for v in a);neutral=sum(v['robust_synergy_both_singles_neutral'] for v in a)
proposal=f'''## 次の実験案（未開始）

E150案：仮変更後の感度を測り直して2手目を選ぶ、条件付き2座標候補生成。

今回の相互作用改善{total}候補中、単独2個とも両形状で精度同数だったものは{neutral}候補。残りは少なくとも片方の単独変更が一方の形状で精度悪化する。したがって、精度同数更新を許すだけの案を今回の結果から優先する根拠は弱い。集計時の暫定次案をこの案に置き換える。事前基準や実験結果は変更しない。

E149の組合せは元の状態での感度の和、または固定乱数で選んでおり、変更間の相互作用を候補生成へ直接反映していない。次は第1変更Aを仮適用した状態で同層の感度を再測定し、第2変更Bを選ぶ。単独Aが精度悪化してもモデルへ確定せず、A+Bの同時変更を元状態と比較して採否を決める。親の統計を分岐ごとに復元し、仮評価で共有EMAを汚さない。潜在連続重み・逆伝播・STEを導入しない。

通常の元状態感度によるペアを対照に、仮変更後感度による条件付きペアを比較する。追加測定そのものの効果を分けるため、同じ第1変更・同じ第2測定batchを用い、対照の第2感度も元状態で測り直す対応比較を設ける。候補枠数・2座標の変更数・感度測定回数を揃え、構築費用込みでも比較する。元画像と通常全train精度採否を維持し、最終的な手法採用は固定時間の終端検証精度で判断する。

まず固定状態で、条件付き生成が同じ評価予算で相互作用改善候補を拾いやすいか調べる。後半3親のみの偏りを確認するため、事前に固定した初期/中期状態を含める設計とし、有望なら短期学習および別課題へ進む。これは結果に基づく次の仮説であり、有効性を確認した手法ではない。具体的な候補数・状態・採否の実行プロトコルは開始前に固定する。E150は未開始。
'''
for p in [r/'README.md',e.HERE.parent/'doc/TDT-v6.0_E149_三値更新の相互作用診断.md']:
 body=p.read_text();assert body.count('## 次の実験案（未開始）')==1;p.write_text(body.split('## 次の実験案（未開始）')[0]+proposal)
e.dump(r/'next_proposal.json',dict(proposal='conditional_two_coordinate_sensitivity',robust_synergy_candidates=total,both_singles_neutral=neutral,diagnostic_gates_unchanged=True,next_experiment_started=False,reason='Most observed synergy is not neutral-only; original-state additive pair ranking does not model conditional effects.'))
src=r/'analysis_sources';shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()});e.archive()
p=e.HERE/'RESEARCH_STATUS_20260924.md';body=p.read_text();body=body.replace('未達のため短期学習へ移行せず、次案E150は精度同数時だけCE改善更新を許す辞書式採否。終端精度で判定、画像固有変更なし。未開始。','未達のため短期学習へ移行せず。相互作用改善8候補のうち両単独同数は1候補だったため、暫定の同数更新案より、仮変更後に感度を測り直して2手目を選ぶ条件付き2座標生成を次案E150とする。測定回数を揃えた元状態再測定対照、初期/中期状態も含める設計。画像固有変更なし。事前基準・結果は不変、次実験未開始。');p.write_text(body)
print('E149 next proposal refined; results and gates unchanged')
