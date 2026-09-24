"""Create the E125 report, figure and verified archive from saved measurements."""
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE/'results/e125-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(x):return '—' if x is None else f'{100*x:.1f}%'
def fmt(x):return '—' if x is None else f'{x:.4f}'
def main():
    d=read(ROOT/'summary.json');decision=read(ROOT/'FINAL_DECISION.json');assert d['status']=='complete' and read(ROOT/'INTEGRITY_AUDIT.json')['passed']
    success=decision['status']=='history_followup_supported'
    lines=['# E125：後半候補品質の履歴長依存','','2026-09-24 UTC。E124の固定モデル診断で用いた8回の統計再構成が、候補順位のbatch依存性に関与するかを調べた。E125は学習精度の比較ではなく、固定checkpointでの履歴長の対応比較である。','','**判定：'+('事前固定した「より長い履歴を調べる根拠あり」の診断基準を通過した。' if success else '事前固定した「より長い履歴を調べる根拠あり」の診断基準は未達だった。')+'**','','親はE71とE122のseed0 CE-best。各親×3抽出×16層の96単位について、同じ提案P・選択S・guard G・参考Rを使い、統計訪問回数1/8/32の3条件（計288条件）を測定した。重み更新、validation/test/diagnostic holdout評価は0回。','','履歴はS/G/Rを除いた25,424例から、各回8,192例を抽出して構築した。履歴batch間には重複があり、訪問数×8,192が異なるデータ数を意味するわけではない。履歴prefixを条件間で共有し、最後に共通Pで測定した。t32でも実学習の過去履歴や統計の定常状態を再現したとは主張しない。','','## 候補品質','','主指標は上位8単独変更の参考batch平均CE差（負が改善）。各親・履歴条件で48単位×8候補＝384変更を集計した。','','|親|訪問数|上位候補の平均R-CE差|上位R改善率|順位外R改善率|P上のq順位相関|R上のq順位相関|','|---|---:|---:|---:|---:|---:|---:|']
    for name in ['e71','e122']:
        for t in ['1','8','32']:
            a=d['summaries'][name][t]['all'];lines.append(f"|{name.upper()}|{t}|{a['reference_top_single']['mean_delta']:.8f}|{pct(a['reference_top_single']['improving_rate'])}|{pct(a['reference_outside_single']['improving_rate'])}|{fmt(a['proposal_q_spearman']['mean'])}|{fmt(a['reference_q_spearman']['mean'])}|")
    lines+=['','![履歴長と候補品質](../tdt_mnist/results/e125-v60-20260924/history_comparison.png)','','図：同じ親・抽出における履歴長比較。上段は参考batchでの上位単独候補の平均CE差、下段は順位相関。3本の線は独立初期化ではなくデータ抽出の違い。','','Spearmanは各単位の上位8＋順位外8の単独候補で計算し平均した。条件ごとに候補座標も変わるため、同じ候補母集団における相関差とは解釈しない。t1のRMSスコアはほぼ符号だけとなり、同順位・epsilon依存にも注意が必要。絶対CE差≤1e−7の件数はsummary.jsonに保存した。','','## 32回と8回の対応差','','主指標のt32−t8。負なら32回で候補の参考batch平均CE差が低い。','','|親|抽出0|抽出1|抽出2|全抽出で主指標改善|改善率+5ポイント以上|非採択を含む仮想更新CE改善|総合判定|','|---|---:|---:|---:|---|---|---|---|']
    for name,v in decision['decisions'].items():
        a=v['paired_top_mean_differences_by_data_order'];c=v['criteria'];lines.append(f"|{name.upper()}|{a[0]:.8f}|{a[1]:.8f}|{a[2]:.8f}|{c['all_three_data_orders_lower_top_mean']}|{c['top_improvement_rate_gain_at_least_5pp']}|{c['lower_virtual_reference_delta_per_unit']}|{'通過' if v['passed'] else '未達'}|")
    lines+=['','両親それぞれで全3抽出の主指標改善、上位R改善率が+5ポイント以上、非採択を0とする全48単位平均仮想更新R-CE差の改善をすべて要求した。これは診断の次段階へ進む根拠の基準であり、学習則採択や長時間学習の成功基準ではない。','','## 仮想採否','','Sでk0/1/2/4/8/16/32からCE最小候補を選び、Gで厳密改善なら仮想採択。実際には重みを変えていない。','','|親|訪問数|S改善候補|G通過|G通過後R悪化|全48単位平均仮想更新R-CE差|','|---|---:|---:|---:|---:|---:|']
    for name in ['e71','e122']:
        for t in ['1','8','32']:
            a=d['summaries'][name][t]['all'];s=a['selection'];lines.append(f"|{name.upper()}|{t}|{s['nonzero_improving']}|{s['accepted']}|{s['reference_worse_after_guard']}/{s['accepted']}|{a['virtual_reference_delta_per_unit']:.8f}|")
    lines+=['','参考Rはtrain内の一batchで、母集団目的ではない。少数の仮想採択の悪化割合を真の誤採択率と呼ばない。3抽出は独立初期化ではなく、層・候補の独立性も仮定した有意差検定は行っていない。','','## 解釈と範囲','','8回と32回は同じ評価batchと共通履歴prefixで比較したため、今回の固定状態・再構成手順における履歴長の影響を観測できる。ただしE71とE122では親モデルと行指数が同時に異なるので、親間差から行指数の因果効果は導かない。E124とは抽出乱数が異なり、E124とE125の単純差は履歴長効果ではない。','','最終精度の改善やSTE超えは今回も評価していない。履歴長だけで停滞を解決するとの結論は、上記の事前基準と観測範囲を超える。次の学習則候補を試す場合は別番号・別プロトコルで短時間比較から行う。','','## 費用・監査','','全288条件×22候補×4batch＝25,344候補batch評価。親ごとに全16層の有限差分・行指数oracle・共有graph・合法候補・通常FP32評価を監査。各条件の統計をNumPy FP64と照合し、Pのraw感度・変更なしCEが3条件で一致することを確認した。初回抽出の全16層×全3条件×22候補はeager FP32評価と誤差1e−6未満で一致した。独立集計で凍結ソース/親SHA256、batch対応、CE差、候補選択、干渉量を再検証した。','','|親|graph準備秒|事前監査秒|診断秒（追加監査含む）|','|---|---:|---:|---:|']
    for v in d['cost']['timings']:lines.append(f"|{v['model'].upper()}|{v['preparation_seconds']:.3f}|{v['audit_seconds']:.3f}|{v['diagnostic_seconds']:.3f}|")
    lines+=['','保存差分はFP32減算を経ているため、FP64での差分再構成と19件で微小差があった（最大1.49e−8）。全件がFP32算術と厳密一致し、半ULP以内かつ符号不変であることを確認。一次測定・採否・事前基準は変更していない。詳細はNUMERICAL_AUDIT_NOTE.md。','',f"データ準備後の全体時計：{d['cost']['total_seconds']:.3f}秒。データ準備はenvironment.jsonに別記。元checkpointの学習費用・過去探索・事後集計は含まない。",'', '一次結果：`tdt_mnist/results/e125-v60-20260924/`。計画：`tdt_mnist/E125_HISTORY_DIAGNOSTIC_PROTOCOL.md`。`summary.json`に全条件・抽出別集計、`FINAL_DECISION.json`に基準判定、`candidates.csv`と各単位JSONに一次測定を保存。']
    report=BASE/'doc/TDT-v6.0_E125_履歴長診断.md';report.write_text('\n'.join(lines)+'\n');(ROOT/'README.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for col,name in enumerate(['e71','e122']):
        for seed in ['0','1','2']:
            a=[d['summaries'][name][t]['by_data_order'][seed] for t in ['1','8','32']]
            axes[0,col].plot([1,8,32],[v['reference_top_single']['mean_delta'] for v in a],marker='o',label=f'Data order {seed}')
            axes[1,col].plot([1,8,32],[v['reference_q_spearman']['mean'] for v in a],marker='o')
        axes[0,col].set_title(name.upper());axes[0,col].legend(fontsize=8)
        for row in [0,1]:
            axes[row,col].set_xscale('log',base=2);axes[row,col].set_xticks([1,8,32],['1','8','32']);axes[row,col].axhline(0,color='gray',linewidth=.7);axes[row,col].grid(alpha=.2);axes[row,col].set_xlabel('Moment visits')
    axes[0,0].set_ylabel('Top-single reference CE change');axes[1,0].set_ylabel('Mean reference Spearman rho')
    fig.suptitle('E125: fixed checkpoints, paired batches, no weight updates');fig.savefig(ROOT/'history_comparison.png',dpi=180);plt.close(fig)
    src=ROOT/'analysis_sources';src.mkdir(exist_ok=True)
    for name in ['report_v60_e124.py','report_v60_e125.py','package_v60_e125.py']:(src/name).write_bytes((HERE/name).read_bytes())
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report]
    manifest={str(p.relative_to(BASE)):sha(p) for p in files};(ROOT/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(ROOT/'archive_manifest.json')
    archive=BASE/'doc/TDT-v6.0_E125_実験データ.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(BASE))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    print(report);print('Archive verified')
if __name__=='__main__':main()
