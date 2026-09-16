"""Saved-data-only first-stage TDT-v6.0 report; never evaluates official test."""
import csv,json,statistics,hashlib,zipfile
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_v60 import ROOT,HERE
from experiment_v59 import dump

def main():
    summaries={p.parent.name:json.loads(p.read_text()) for p in (ROOT/'runs').glob('*/summary.json')}
    assert len(summaries)==9
    assert all(s['test_evaluations']==0 for s in summaries.values())
    groups=defaultdict(list)
    for name,s in summaries.items():groups[s['config']['method'] if 'method' in s['config'] else 'ste'].append(s)
    text=['# TDT-v6.0 第一段階：E31–E34', '', '本稿は更新診断と600秒までの学習pilot。最終的な到達精度・収束上限の報告ではない。',
      '99,954三値重み・16線形層、残差係数0.5、A8入力、固定スケール。学習50,000例、validation5,000例。test評価0回。',
      'v5.9と同じ分割であり、診断集合には過去E30での使用歴がある。新しい未使用testとして扱わない。','',
      '## E31–E33：診断', '3seed×4状態×3層×4反復＝144条件、各12方式。全結果はdiagnostic_summary.csvを参照。',
      'E31は中間線形出力に例ごとの独立Rademacher摂動を加え、後続forwardの損失差から感度を推定。局所行列積で合法な隣接三値変更を採点する。',
      'E32は同じ候補数で行・列にまとまった変更と非構造化変更を比較。E33は同じ候補集合の固定batch評価と段階的削減を比較。',
      '候補作成に学習batchを使用し、別の学習batchでguard。独立診断集合は更新候補・採否へ戻さない。',
      'E34への判定は初期・途中状態を合算した改善/workが各seedで正、かつC8/direct対照より大きいこと。初期状態の改善に支配され得るため、高精度域での優位とは区別する。',
      '通過方式の探索seed0順位でE31-output-r0.05-k8を選択。追加seedは通過確認に使った。','',
      '## E34：時間を揃えた学習pilot',
      '提案法はB128・16方向・半径0.05・1層内最大8隣接更新・guard128、層を循環。CUDA Graphで高速化。逆伝播なし。',
      'C8対照はK256/B512/b128/k16/閾値16の固定設定。v5.9の全段階を再演したものではない。',
      'STE固定対照は既存高速実装、Adam lr0.003、最大100epoch、既存早期終了。先に終了した場合は実費と終了結果を示す。',
      '平均±標本SD、各3seed。checkpointはvalidation損失で選ぶ。',
      '方式 | 選択validation精度 % | 選択validation損失 | 実測学習ループ秒',
      '--- | ---: | ---: | ---:']
    for method in ['ste','c8','output']:
        ss=groups[method]
        def fmt(values):return f'{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}'
        text.append(f"{method} | {fmt([s['best_validation']['accuracy']*100 for s in ss])} | {fmt([s['best_validation']['loss'] for s in ss])} | {fmt([s.get('loop_seconds',s.get('seconds')) for s in ss])}")
    text+=['','30/120/600秒の最初の完了更新で保存するため境界超過がある。Graph準備は学習時計から除外し、forward-onlyの準備秒を個別summaryへ記録。',
      '提案法の費用はprefix/suffixを通過した線形層×例数を別途記録。行列の形、局所採点積、quantizationを同一FLOPsへ換算した値ではない。',
      '## 判定上の限界', 'この段階ではtestを測らず、最終的な汎化性能やv5.9の最良拡張への優位を確定しない。診断の改善が学習に移るかをvalidation曲線で評価する。',
      '構造探索・停止条件・完全な費用の定義は同梱E31_E34_V60_PROTOCOL.md、個別設定・曲線・監査を参照。']
    fig,ax=plt.subplots(figsize=(9,5))
    colors={'ste':'C0','c8':'C1','output':'C2'}
    for name,s in sorted(summaries.items()):
        method=s['config'].get('method','ste');rows=list(csv.DictReader((ROOT/'runs'/name/'metrics.csv').open()))
        ax.plot([float(r['seconds']) for r in rows],[float(r['val_accuracy'])*100 for r in rows],color=colors[method],alpha=.65,label=method if s['config']['seed']==0 else None)
    ax.set(xlabel='Learning loop seconds (Graph preparation excluded)',ylabel='Validation accuracy (%)',title='E34: matched 99,954 ternary weights / 16 layers; three seeds')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(ROOT/'E34-learning-curves.png',dpi=160);plt.close(fig)
    doc=HERE.parent/'doc/TDT-v6.0_第一段階.txt';doc.write_text('\n'.join(text)+'\n')
    archive=HERE.parent/'doc/TDT-v6.0_第一段階_実験データ.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(doc,str(doc.relative_to(HERE.parent)))
        for p in sorted(ROOT.rglob('*')):
            if p.is_file() and (p.suffix in ['.json','.csv','.py','.md','.png'] or p.name=='best.pt'):
                z.write(p,str(p.relative_to(HERE.parent)))
    dump(ROOT/'E34-PUBLICATION.json',dict(doc=str(doc),archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),test_evaluations=0))
    print('FIRST-STAGE REPORT',doc,flush=True)
if __name__=='__main__':main()
