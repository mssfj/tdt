"""Publish E124 descriptive results and verified local archive."""
import csv,hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE/'results/e124-v60-20260924'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(v):return '—' if v is None else f'{100*v:.1f}%'
def num(v):return '—' if v is None else f'{v:.4f}'
def main():
    data=json.loads((ROOT/'summary.json').read_text());assert data['status']=='complete'
    assert json.loads((ROOT/'INTEGRITY_AUDIT.json').read_text())['passed']
    lines=['# E124：固定した後半モデルの候補品質診断','','2026-09-24 UTC。E123の再現基準未達を受け、原稿H3/H5をtrainのみで診断した。重み更新、validation/test/diagnostic holdout評価はすべて0回。','','E71とE122のseed0 CE-bestを固定し、各モデル3通りのデータ抽出×16層を測定した。各単位で8回の感度測定からモーメントを再構成した。過去の学習履歴にあったモーメントの再現ではなく、学習の停滞原因を確定する実験ではない。','','各単位で、提案・選択・guard・参考batchを各8192例で非重複抽出。統計構築にも選択/guard/参考の例を使わない。参考batchもtrainから取り、未知データや母集団真値とは呼ばない。','','## 順位と単独変更の品質','','単独候補はq順位上位8座標と、上位32以外から一様抽出した8座標。各々最良合法方向を測り、負スコアでの絞り込みはしていない。全16候補内の順位相関を各単位で計算して平均した。Spearmanは同順位を平均順位とし、定数系列の単位は未定義として除外した。','','|親|上位単独の参考batch改善率|順位外単独の参考batch改善率|q予測と参考CE差の順位相関|現在g予測と参考CE差の順位相関|','|---|---:|---:|---:|---:|']
    for name in ['e71','e122']:
        a=data['summaries'][name]['all'];lines.append(f"|{name.upper()}|{pct(a['reference_top_single']['improving_rate'])}|{pct(a['reference_outside_single']['improving_rate'])}|{num(a['reference_q_spearman']['mean'])}|{num(a['reference_g_spearman']['mean'])}|")
    lines+=['','同じ提案batchでの相関と比較すると、別batchへの移行時に順位対応が弱まっている。候補は提案batchを使って生成されるため、同batchでの相関には選択の影響がある。有限差分自体の誤差とbatch依存性の因果寄与は分離しきれていない。','','|親|提案batchのq順位相関|参考batchのq順位相関|提案batchの上位単独改善率|参考batchの上位単独改善率|','|---|---:|---:|---:|---:|']
    for name in ['e71','e122']:
        a=data['summaries'][name]['all'];lines.append(f"|{name.upper()}|{num(a['proposal_q_spearman']['mean'])}|{num(a['reference_q_spearman']['mean'])}|{pct(a['proposal_top_single']['improving_rate'])}|{pct(a['reference_top_single']['improving_rate'])}|")
    lines+=['','各群384単独変更/モデル。候補は層・モデル状態を共有するため独立標本とは扱わない。改善率はCE差<0の割合。絶対差≤1e−7の件数はsummary.jsonに併記した。qは順位用であり、その数値を校正済みのCE予測量とは解釈しない。','','## 選択とguardのbatch依存','','実学習と同じ入れ子k=0/1/2/4/8/16/32から選択batchのCE最小を選び、guardでもCEが厳密に低ければ仮想採択する。重みには反映しない。','','|親|選択batchで改善した非ゼロ候補|guard棄却|guard通過|通過後に参考batchで悪化|通過後の平均参考CE差|','|---|---:|---:|---:|---:|---:|']
    for name in ['e71','e122']:
        s=data['summaries'][name]['all']['selection'];lines.append(f"|{name.upper()}|{s['nonzero_improving']}/48|{s['guard_rejected']}|{s['accepted']}|{s['reference_worse_after_guard']}/{s['accepted']}|{s['mean_reference_delta_after_guard'] if s['mean_reference_delta_after_guard'] is not None else '—'}|")
    lines+=['','これは有限な別train batchとの符号不一致であり、真の誤採択率ではない。guardが一般に有効/無効だとの結論も、この固定モデル診断だけでは出せない。','','## 複数変更の干渉','','干渉量は「集合変更の実測CE差 − 対応する単独変更のCE差の和」。正なら単独和が予測するほど改善しなかったことを示す。量子化・非線形性・有限変更を含み、純粋なHessian交差項の測定ではない。','','|親|k|平均干渉量（参考batch）|干渉量が正の割合|単独和は改善、集合は非改善|','|---|---:|---:|---:|---:|']
    for name in ['e71','e122']:
        for k in [2,4,8]:
            a=data['summaries'][name]['all'][f'reference_interaction_k{k}'];lines.append(f"|{name.upper()}|{k}|{a['mean']:.8f}|{pct(a['positive_rate'])}|{a['sum_improves_but_set_does_not']}/48|")
    lines+=['','## 抽出ごとの結果','','|親|抽出seed|上位単独改善率|順位外単独改善率|q順位相関|guard通過後の参考悪化|','|---|---:|---:|---:|---:|---:|']
    for name in ['e71','e122']:
        for seed,a in data['summaries'][name]['by_data_order'].items():
            s=a['selection'];lines.append(f"|{name.upper()}|{seed}|{pct(a['reference_top_single']['improving_rate'])}|{pct(a['reference_outside_single']['improving_rate'])}|{num(a['reference_q_spearman']['mean'])}|{s['reference_worse_after_guard']}/{s['accepted']}|")
    lines+=['','## 解釈の範囲','','順位外の改善率は全座標中の改善候補数を直接表すものではない。上位8と順位外8という標本設計に限った値である。E71は行指数0、E122は行指数1なので、両親の差を行正規化単独の効果と解釈しない。3抽出は独立初期化seedではなく、独立性を仮定した有意差検定は行わない。','','H3の予測順位、有限変更の干渉、H5の採否batch変動を分ける観測が得られた。原初期化からの精度改善やSTE超えの証拠は追加されていない。学習則の変更を試す場合は別番号の短時間比較として候補と採否基準を固定する。','','## 数値監査と保存','','全96単位×22候補×4batch＝8448候補batch評価。各親の全16層で有限差分・行指数oracle・合法候補・共有graph順序を監査。診断用22候補は全16層の初回抽出でeager通常FP32 full forwardとの誤差<1e−6を確認。親と凍結ソースSHA256、重み/scale不変、CE差・干渉量の独立再計算を確認した。','','|親|graph準備秒|学習前監査秒|診断秒（候補監査含む）|','|---|---:|---:|---:|']
    for t in data['cost']['timings']:lines.append(f"|{t['model'].upper()}|{t['preparation_seconds']:.3f}|{t['audit_seconds']:.3f}|{t['diagnostic_seconds']:.3f}|")
    lines += ['',f"全体時計（データ準備後）{data['cost']['total_seconds']:.3f}秒。データ準備はenvironment.jsonに別記。元checkpoint学習・過去探索・事後集計は含まない。",'', '一次結果：`tdt_mnist/results/e124-v60-20260924/`。`summary.json`に集約、各親の`s*-l*.json`に候補単位の予測・CE・採否を保存。`E124_LATE_QUALITY_PROTOCOL.md`が実行前計画。']
    report=BASE/'doc/TDT-v6.0_E124_後半候補品質診断.md';report.write_text('\n'.join(lines)+'\n');(ROOT/'README.md').write_text('\n'.join(lines)+'\n')
    table=[]
    for name in ['e71','e122']:
        for p in sorted((ROOT/name).glob('s*-l*.json')):table.extend(json.loads(p.read_text())['rows'])
    fields=sorted(set().union(*(r.keys() for r in table)))
    with (ROOT/'candidates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)
    src=ROOT/'analysis_sources';src.mkdir(exist_ok=True)
    for name in ['report_v60_e124.py','package_v60_e124.py']:(src/name).write_bytes((HERE/name).read_bytes())
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report]
    manifest={str(p.relative_to(BASE)):sha(p) for p in files};(ROOT/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(ROOT/'archive_manifest.json')
    archive=BASE/'doc/TDT-v6.0_E124_実験データ.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(BASE))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    print(report);print('Archive CRC and all artifact SHA256 checks passed')
if __name__=='__main__':main()
