"""Package the completed E126 screen and conditional replications."""
import csv,hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=HERE/'results/e126-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    d=read(ROOT/'FINAL_DECISION.json');assert d['status']!='confirmation_pending';assert read(ROOT/'INTEGRITY_AUDIT.json')['passed']
    labels=dict(rms='RMS対照',exact_same='同batch・実測順位',exact_independent='別batch・実測順位')
    lines=['# E126：通常FP32・別batchによる有限変更の再順位付け','','2026-09-24 UTC。E124/E125の診断に続き、E71の同じCE-bestから短時間の追加学習を比較した。親はvalidation97.64%、CE0.07637000694274902、seed0原初期化からの親学習3765.132秒を要している。今回の結果を原初期化から30秒で得た値とは扱わない。','','**判定：'+{'failed_short_screen':'初回の短時間基準未達。追加データ順確認・長時間延長は行わない。','failed_short_confirmation':'追加データ順での再現基準未達。長時間延長は行わない。','passed_short_confirmation':'短時間再現基準を通過。最終精度・独立初期化seed・test優位は未確認。'}[d['status']]+'**','','## 比較内容','','共通B8192、半径.01、統計reset、RMS感度、ReLU、9×10入力、99954三値コード、16線形層、A8、固定scale。各stepでP/R/S/Gの4batchを非重複抽出。全方式でSによる入れ子k選択と独立Gでの厳密改善確認を行う。各30秒、約5秒ごとのvalidation CE最小checkpointを選び、親も選択対象。','','- RMS対照：感度のRMSスコア順位から入れ子k0/1/2/4/8/16/32を作る。','- 同batch・実測順位：q上位16と上位32以外から抽出した16座標について、qで最良合法方向を固定。変更なし＋32単独変更を提案Pの通常FP32 full forwardで測り、CE改善した変更を実測順に並べて入れ子を作る。','- 別batch・実測順位：同じ混合候補則だが、再順位付けのCE測定だけ別batch Rを使う。','','E93/E94は安定代理suffix・同proposal batch・上位32/64の両方向評価・B128/2048であり、E126と異なる。RMS対照からの差は、混合候補・実測順位・追加費用を含む構成全体の差。時間予算によって更新回数も変わるため、同/別batch方式間の精度差だけから候補品質単独の因果効果を確定しない。','','## CE選択結果','','|データ順|方式|精度|CE|best step|総step数|採択数|変更コード総数|学習秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in d['records']:lines.append(f"|{r['data_order_seed']}|{labels[r['mode']]}|{100*r['accuracy']:.2f}%|{r['loss']:.9f}|{r['best_step']}|{r['steps']}|{r['accepted']}|{r['changes']}|{r['learning_seconds']:.3f}|")
    if all(r['best_step']==0 for r in d['records']):lines+=['','全条件でCE最小checkpointは親（step0）のままだった。採択更新は生じたが、今回の評価時点では親を上回るvalidation CEは得られなかった。']
    lines+=['','合格条件は対照より厳密に高精度・低CE、かつ親より+0.04ポイント以上・低CE。複数通過時はCE最小、精度最大、別batch優先で1方式を固定し、追加データ順1/2に同じ基準を要求した。初期化は全条件で同じseed0親であり、独立初期化の再現性ではない。','','### 初回判定','']
    for mode,tests in d['screen']['criteria'].items():lines.append(f"- {labels[mode]}：{'通過' if all(tests.values()) else '未達'}。未達項目：{', '.join(k for k,v in tests.items() if not v) or 'なし'}。")
    if d['replications']:
        lines+=['','### 追加確認','']
        for r in d['replications']:lines.append(f"- データ順{r['data_order_seed']}：{'通過' if r['passed'] else '未達'}。未達項目：{', '.join(k for k,v in r['criteria'].items() if not v) or 'なし'}。")
    lines+=['','![初回30秒のvalidation曲線](../tdt_mnist/results/e126-v60-20260924/screen_curves.png)','','図は各評価時点そのもののvalidation値を示す。表のCE選択値とは区別する。点線は共通親。全条件が同じ既存親から始まり、準備/監査は横軸の外。','','## 検証と費用','','CPU48ケースで合法方向・混合候補・tie・非改善・入れ子再構成を独立列挙。全条件で全16層の感度・共有graph・通常FP32評価を監査。実測順位方式は実親の全16層、P/R両batchの33候補と再構成7候補/guardをeager full forwardと誤差1e−6未満で比較し、監査後統計をresetした。','','事後監査は親/凍結ソースSHA256、CSVからのCE選択、全stepの選択/guard判定・workを検証。実測順位方式は保存した候補・方向・採否を親から再適用し、best/last checkpointが一致することを確認。固定scale・三値合法性も確認した。test評価0回。','','|データ順|方式|準備秒|監査秒|学習秒|','|---|---|---:|---:|---:|']
    for r in d['records']:lines.append(f"|{r['data_order_seed']}|{labels[r['mode']]}|{r['preparation_seconds']:.3f}|{r['audit_seconds']:.3f}|{r['learning_seconds']:.3f}|")
    lines+=['',f"合計学習時計{sum(r['learning_seconds'] for r in d['records']):.3f}秒、準備{sum(r['preparation_seconds'] for r in d['records']):.3f}秒、監査{sum(r['audit_seconds'] for r in d['records']):.3f}秒。データ準備・事後集計・既存親の学習費は別。追加33候補評価は学習時計とworkに算入。workは線形層×例数で総FLOPsではない。",'', '短時間の結果だけから最終精度やSTE超えを主張しない。E124/E125の固定状態診断から学習への移行を試す探索的比較であり、未達でも通常FP32再順位付け全般の不可能性は示さない。', '', '一次結果：`tdt_mnist/results/e126-v60-20260924/`。計画：`E126_EXACT_RERANK_PROTOCOL.md`。`FINAL_DECISION.json`と`INTEGRITY_AUDIT.json`に判定・監査を保存。各runの`steps.json`に候補・再順位付けCE・選択・guardの記録がある。']
    report=BASE/'doc/TDT-v6.0_E126_実測再順位付け.md';report.write_text('\n'.join(lines)+'\n');(ROOT/'README.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for mode in ['rms','exact_same','exact_independent']:
        rows=list(csv.DictReader((ROOT/'screen'/f'{mode}-s0'/'metrics.csv').open()));best=rows[0];t=[];loss=[];acc=[]
        for r in rows:
            if float(r['loss'])<float(best['loss'])-1e-7:best=r
            t.append(float(r['seconds']));loss.append(float(r['loss']));acc.append(100*float(r['accuracy']))
        axes[0].plot(t,acc,marker='.',label=mode);axes[1].plot(t,loss,marker='.',label=mode)
    axes[0].set_ylabel('Validation accuracy (%)');axes[1].set_ylabel('Validation loss')
    axes[0].axhline(97.64,color='gray',linestyle='--',label='parent');axes[1].axhline(.07637000694274902,color='gray',linestyle='--',label='parent')
    for ax in axes:ax.set_xlabel('Additional learning seconds');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('E126: same E71 parent, data order 0');fig.savefig(ROOT/'screen_curves.png',dpi=180);plt.close(fig)
    analysis=ROOT/'analysis_sources';analysis.mkdir(exist_ok=True)
    for name in ['report_v60_e126.py','package_v60_e126.py']:(analysis/name).write_bytes((HERE/name).read_bytes())
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report]
    manifest={str(p.relative_to(BASE)):sha(p) for p in files};(ROOT/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(ROOT/'archive_manifest.json')
    archive=BASE/'doc/TDT-v6.0_E126_実験データ.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(BASE))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    print(report);print('Archive CRC and all SHA256 hashes verified')
if __name__=='__main__':main()
