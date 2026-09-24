"""Publish E127 fit/guard findings with per-example evidence and verified archive."""
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE/'results/e127-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    d=read(ROOT/'summary.json');assert d['status']=='complete' and read(ROOT/'INTEGRITY_AUDIT.json')['passed']
    labels={'ste_best':'STE best','e71_best':'E71 best','e71_last':'E71 last','e122_best':'E122 best','e122_last':'E122 last','e126_rms_last':'E126 RMS last','e126_exact_same_last':'E126 同batch last','e126_exact_independent_last':'E126 別batch last'}
    lines=['# E127：全train適合とguard採否の切り分け','','2026-09-24 UTC。ユーザー指定の①適合不足と汎化差、②全train目的に対する採否を診断した。保存済み8モデルと、E126の選択後非ゼロ候補74件を対象とした。新規学習・方式採択・test評価は行っていない。','','**主な所見：最終精度不足を、単純なtrain適合不足やguard誤採択だけで説明することはできない。** E71 bestはtrain精度でSTEを上回る一方、validation精度は低い。E126別batch方式は採択7件すべてで全train CEを改善したが、終端validation CEと精度は親より悪化した。同batch方式には全train基準の悪化採択もある。改善すべき箇所を一つに決めつけず、両方を区別する必要がある。','','## ① 保存モデルの全train適合','','主評価は通常FP32モデル・256例chunk。例別CEをFP64で平均した。train50,000例、既存validation5,000例。全モデル同じ入力・推論構造・seed0固定scale。STEの潜在重みや逆伝播は使用せず、保存された三値コードで評価した。','','|モデル|train精度|train誤分類|train CE|validation精度|validation誤分類|validation CE|','|---|---:|---:|---:|---:|---:|---:|']
    for r in d['endpoints']:
        t,v=r['train'],r['validation'];lines.append(f"|{labels[r['model']]}|{100*t['accuracy']:.3f}%|{t['errors']}|{t['loss']:.9f}|{100*v['accuracy']:.2f}%|{v['errors']}|{v['loss']:.9f}|")
    lines+=['','E71 bestのtrain精度99.144%はSTE99.074%より高いが、train CEは0.032379対0.028897でまだ高い。「train誤分類が多すぎる」という説明だけでは不十分であり、CEと精度の違いも残る。単一seedの比較なので、一般的な原因や統計的優位を主張しない。','','### 親/選択checkpointから終端への変化','','負のCE差・誤分類数差が改善。E71/E122はbest→last、E126は共通親E71 best→各last。','','|比較|train CE差|validation CE差|train誤分類数差|validation誤分類数差|','|---|---:|---:|---:|---:|']
    for r in d['endpoint_comparisons']:lines.append(f"|{labels[r['before']]} → {labels[r['after']]}|{r['train_ce_delta']:+.9f}|{r['validation_ce_delta']:+.9f}|{r['train_error_delta']:+d}|{r['validation_error_delta']:+d}|")
    lines+=['','E71/E122のbest→lastではtrain CEが改善してもvalidation CEが悪化した。validation CEで選んだbestと終端を比較しているため、validation悪化には選択の影響もある。一般的な汎化機序や過学習の原因をこの比較だけで確定しない。','','E126別batch方式ではtrain CEは低下したが、train誤分類数は2枚増え、validation誤分類数も2枚増えた。CEの改善をそのまま精度改善とみなせない具体例である。一方、RMS対照と同batch方式は全train CE・validation CEの両方が悪化した。','','## ② guardに渡った74候補の全train評価','','E126同batch/別batch方式の各111stepを親から再構成した。Sが選んだ非ゼロ候補は36/38件、採択9/7件、棄却27/31件。各候補を実際の変更直前モデルと比較した。棄却候補は反実仮想として評価し、実軌跡には反映していない。','','全train CE差が−1e−7未満なら改善、+1e−7超なら悪化、それ以外は数値近傍。256例chunkと8192例chunkで分類が変わる3件を「形状依存」として頑健集計から除外した。これは評価kernelの形状に伴う数値差への対処で、事前閾値を変更していない。','','|方式・判定|全件数|形状依存で除外|頑健集計の分母|全train改善|全train悪化|数値近傍|','|---|---:|---:|---:|---:|---:|---:|']
    names={'exact_same':'同batch','exact_independent':'別batch'}
    for mode,groups in d['guard_counts'].items():
        for kind,a in groups.items():
            c=a['robust_counts'];lines.append(f"|{names[mode]}・{'採択' if kind=='accepted' else '棄却'}|{a['total']}|{a['shape_sensitive']}|{a['robust_denominator']}|{c['improving']}|{c['worsening']}|{c['near_zero']}|")
    lines+=['','- 同batch方式：採択9件中4件が全train CEを悪化。頑健な棄却25件中13件は全train CEを改善する候補だった。','- 別batch方式：採択7件はすべて全train CEを改善。頑健な棄却30件中5件は全train CEを改善する候補だった。','','この件数は「全train経験目的に対する採否」であり、未知testや母集団に対する誤採否率ではない。全trainには選択/guardに使った例も含まれる。少数・単一データ順の軌跡で、両方式の差には候補や学習経路の違いもあるため、再順位付けbatchの因果効果を確定しない。','','E124/E125では別train batchでの符号反転を観測したが、それは全train判定とは異なる。本診断では別batch方式の採択7件が全trainを改善した。E124/E125とは候補・軌跡が異なるため件数を直接比較できないが、参考batchでの悪化と全trainでの悪化を区別する必要性を改めて示している。','','### 更新差と終端差の整合性','','採択候補の全train CE差の合計は、同batchで+0.000040768、別batchで−0.000206042。どちらも再構成した終端−親のCE差と厳密一致した。8192例chunk側でも同じ符号で、合計と終端差が一致した。棄却候補の効果は同じ実軌跡の各時点の反実仮想であり、全部採用した場合の合計改善として足し合わせない。','','## 次の判断に使えること','','1. 現在のE71を旧E69の適合不足だけで説明し続けるのは適切でない。最新モデルではtrain精度がSTE以上で、trainへの追加適合とvalidation改善が分離している。','2. 同batch方式には採否改善の余地がある。ただし、全train改善候補を拾うだけで精度が上がるとは言えない。別batch方式がその反例となっている。','3. 次の優先診断は、例別CEの改善/悪化と正解化/誤分類化がどこに集中するか、および現在の学習経路がSTEとどのように違うかである。guardを単に緩めたり全train改善を強制したりする変更は、現段階では最終精度改善として採択しない。','','![全trainとvalidationの変化](../tdt_mnist/results/e127-v60-20260924/fit_guard_summary.png)','','## 監査・費用・限界','','保存S/G batchを乱数から再生成し、全stepの選択とguard損失を再評価した。保存値との差は0、argminとguard符号も一致した。実更新だけを再適用したlastコード/scaleは保存checkpointと完全一致。採択差の合計と終端差の誤差も0だった。','','全train評価は80個の異なるコード状態をキャッシュした。各状態の先頭chunkでgraph/eagerが厳密一致し、最初の採択候補・棄却候補の全train eager照合でも例別CE/予測が一致した。独立集計で例別配列、モデル状態hash、入力/ソースSHA256、全74件の判定と誤分類の変化、両chunk形状での損失差の合計を再検証した。validationは保存8モデルの記述的確認と数値照合にのみ使用し、学習・新checkpoint選択には使っていない。','','形状によるtrain CEや一部予測の差はあるため、両形状の値と形状依存候補を一次結果に保存した。主評価は既存validation評価と同じ256chunkに固定。例別CEのFP64集計とFP32 chunk和の差は最大2.92e−10で、ここで観測した形状差とは区別する。','',f"データ準備後の実行時間{d['cost']['total_seconds']:.3f}秒、graph準備{d['cost']['preparation_seconds']:.3f}秒、全train評価/配列保存{d['cost']['train_evaluation_and_save_seconds']:.3f}秒。事後集計・アーカイブ作成・親学習費用は別。",'', 'RMS方式は更新座標が記録されていないためguard候補の再構成対象外で、終端の適合比較のみ実施。Sでstayとなったstep、選ばれなかった候補、shortlist外は評価していない。探索全体の見落とし率は推定できない。モデルはseed0のみであり、独立初期化の再現性や最終方式のtest優位は未確認。', '', '一次結果：`tdt_mnist/results/e127-v60-20260924/`。`summary.json`、`endpoints.json`、`guard_decisions.csv`、例別損失/予測の`evaluations/`、凍結入力`inputs/`とソース`sources/`、監査JSONを保存。事前計画は`E127_FIT_GUARD_PROTOCOL.md`。']
    report=BASE/'doc/TDT-v6.0_E127_全train適合と採否診断.md';report.write_text('\n'.join(lines)+'\n');(ROOT/'README.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    comp=d['endpoint_comparisons'];x=np.arange(len(comp));width=.36
    axes[0].bar(x-width/2,[r['train_ce_delta'] for r in comp],width,label='Full train');axes[0].bar(x+width/2,[r['validation_ce_delta'] for r in comp],width,label='Validation')
    axes[0].set_xticks(x,['E71\nbest→last','E122\nbest→last','E126\nrms','E126\nsame','E126\nindependent']);axes[0].axhline(0,color='black',linewidth=.8);axes[0].set_ylabel('CE change (negative = improvement)');axes[0].legend();axes[0].grid(axis='y',alpha=.2)
    cats=[];good=[];bad=[]
    for mode in ['exact_same','exact_independent']:
        for kind in ['accepted','rejected']:
            a=d['guard_counts'][mode][kind];cats.append(('same' if mode=='exact_same' else 'independent')+'\n'+kind);good.append(a['robust_counts']['improving']);bad.append(a['robust_counts']['worsening'])
    x=np.arange(4);axes[1].bar(x,good,label='Improves full train');axes[1].bar(x,bad,bottom=good,label='Worsens full train');axes[1].set_xticks(x,cats);axes[1].set_ylabel('Candidates (3 shape-sensitive excluded)');axes[1].legend();axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('E127: fixed-model empirical-train diagnostics, no new training');fig.savefig(ROOT/'fit_guard_summary.png',dpi=180);plt.close(fig)
    analysis=ROOT/'analysis_sources';analysis.mkdir(exist_ok=True)
    for name in ['report_v60_e127.py','package_v60_e127.py']:(analysis/name).write_bytes((HERE/name).read_bytes())
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report]
    manifest={str(p.relative_to(BASE)):sha(p) for p in files};(ROOT/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(ROOT/'archive_manifest.json')
    archive=BASE/'doc/TDT-v6.0_E127_実験データ.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(BASE))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    print(report);print('Archive CRC and all SHA256 hashes verified')
if __name__=='__main__':main()
