"""Publish the frozen, precision-first 24-run recheck."""
import hashlib,json,shutil,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;B=H.parent;R=H/'results/e131-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 s=read(R/'summary.json');a=read(R/'INTEGRITY_AUDIT.json');assert s['status']=='complete' and a['passed'] and a['completed_runs']==24
 names={80:'innovation正規化',62:'辺評価履歴EMA0.5',66:'B2048統計継承',104:'残差ブロック同時更新'}
 labels={'precision_recheck_passed':'短期精度再確認通過','ce_only_candidate':'CEのみ継続候補','recheck_not_met':'再確認未達'}
 passed=[d['family'] for d in s['decisions'] if d['status']=='precision_recheck_passed']
 lines=['# E131：精度・CEと固定終端・CE-bestを分けた短時間再確認','','2026-09-24。E130で見直したE80/E62/E66/E104を、各対照・候補×3対応組×30秒の24runで再確認した。新規の長期間実験・test評価は行っていない。','','**短期精度再確認の通過：'+(', '.join('E'+str(n) for n in passed) if passed else 'なし')+'。** 合格は長期最終候補の絞り込みであり、最終精度改善やSTE超えの認定ではない。過去の合否も変更しない。','','## 固定した条件・判定','','一次指標は固定30秒終端のvalidation精度。5秒ごとと終端で評価したCE-best（初期/親含む）の精度・CE、終端CEは別の指標として保持した。最大accuracyを選ぶことはしていない。終端精度の対応差平均+0.10pp以上、3組中2組以上で正、最悪差−0.20pp以上なら通過。CE悪化だけでは拒否しない。精度基準未達でも平均終端CE改善・全組終端精度非悪化ならCEのみ継続候補とした。閾値は結果を見る前に固定。','','E80/E104は当該系列で未確認だった原初期化seed3/4/5（seed3は他系列で利用歴あり）。E62は旧E61 control seed0/1/2 last、E66は旧E65 rms_reset seed0/1/2 lastを共通親にする。後二者は過去の選抜にも使った親の新データ順確認で、独立の新モデル3seedではない。データ/候補乱数1315000/1316000+組番号。組0/2は対照→候補、組1は逆順。E66はbatch512対2048で、同じ乱数seedでも例集合は同一ではない。系列間の絶対精度は学習段階が違うため順位付けしない。','','E80/E104統計は0、E62履歴は空、E66は親のfirst/second/tを継承。E66の対照も継承するため、batch拡大の比較である。E129のreset/carry要因を追加で混ぜていない。','','## 対応差の集計','','精度差は候補−対照のpp、CE差は負が改善。平均は今回の3組のみで過去の発見seedを混ぜない。ただしE62/E66の親は再利用している。','','|系列|終端精度平均差pp|終端精度差の標本SD|終端CE平均差|CE-best精度平均差pp|CE-best CE平均差|判定|','|---|---:|---:|---:|---:|---:|---|']
 for d in s['decisions']:
  m=d['means'];lines.append(f"|E{d['family']} {names[d['family']]}|{m['last']['accuracy_pp']:+.3f}|{d['terminal_accuracy_sd_pp']:.3f}|{m['last']['ce_delta']:+.7f}|{m['best']['accuracy_pp']:+.3f}|{m['best']['ce_delta']:+.7f}|{labels[d['status']]}|")
 lines+=['','標本SDは3対応差の記述であり信頼区間ではない。統計的優位・同等性を主張しない。','','## 各組の対応差','','|系列|組/初期化seed|終端精度差pp|終端CE差|CE-best精度差pp|CE-best CE差|','|---|---|---:|---:|---:|---:|']
 for d in s['decisions']:
  for r in d['differences']:lines.append(f"|E{d['family']}|{r['pair']}/{r['seed']}|{r['last']['accuracy_pp']:+.3f}|{r['last']['ce_delta']:+.7f}|{r['best']['accuracy_pp']:+.3f}|{r['best']['ce_delta']:+.7f}|")
 lines+=['','## 解釈','','E62は終端精度差+0.42/+0.32/+0.80pp、E66は+0.06/+0.06/+0.32pp、E104は+0.04/+1.08/+0.26ppで、3系列とも全組で精度・CEが改善した。E62/E104はCE-bestと終端の集計も一致。E66も両指標・両時点の平均改善がある。E62の中間段階効果、E66のbatch拡大効果、E104の初期段階効果は別々に確認されたもので、これらを組み合わせた方式の有効性は未検証。','','E80の終端精度差は−0.30/−0.34/−0.40ppで、平均CEも悪化した。seed5のCE-bestでは精度+0.18pp・CE悪化が再現したが、終端では精度−0.40ppへ変わった。過去のCE条件による除外を再確認する価値はあったものの、今回の終端精度規則でも長期候補には残らない。','','今回残った3系列について、過去の全seed厳密改善条件からの落選を無効性の証明と扱うべきでなかったことが裏付けられた。ただし原初期化からの最終精度改善が確認されたわけではない。','今回の終端精度規則と、従来のCE-best精度・CE同時改善規則は異なる。終端とCE-bestが違う符号になる場合はcheckpoint選択の影響を含み、精度とCEが違う符号ならE128で確認した目的の不一致と整合する。原因を例別marginまで断定するデータは今回取得していない。','','通過系列は次の長期候補設計へ進める根拠を得たが、長期方式・段階切替・停止規則は別に固定する必要がある。未達系列はこの条件での再確認未達であり無効の証明ではない。今回の閾値や評価時点を結果を見て変更していない。全24条件で終了し、自動の長期延長は行っていない。','','## 全runの一次結果','','|系列|方式|seed|CE-best精度%|CE-best CE|best step|終端精度%|終端CE|steps|採択|学習時計秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in s['runs']:lines.append(f"|E{r['family']}|{r['mode']}|{r['seed']}|{100*r['best']['accuracy']:.2f}|{r['best']['loss']:.7f}|{r['best_step']}|{100*r['last']['accuracy']:.2f}|{r['last']['loss']:.7f}|{r['steps']}|{r['accepted']}|{r['seconds']:.3f}|")
 learn=sum(r['seconds'] for r in s['runs']);prep=sum(r['preparation_seconds'] for r in s['runs']);audit=sum(r['audit_seconds'] for r in s['runs'])
 lines+=['','## 監査・費用・限界','',f'24run学習時計合計{learn:.3f}秒、graph準備{prep:.3f}秒、事前数値監査{audit:.3f}秒。データ準備・終了後監査/包装は別。E62親は各約30秒、E66親は各約60秒の既存学習費用を要する。学習時計にはvalidation・checkpoint保存・step記録を含め、準備/事前監査は外に置いた。時間予算を合わせた比較でstep数やworkは同一ではない。','','全層数値監査を各runで実施。E66継承のtensor/t完全一致、次のEMA更新のNumPy照合後に再復元。既存の独立CPU参照監査も照合・複製した。全stepのS選択/G採否、合法隣接変更、固定scale、初期状態、層別統計t、CE-best選択/終端値を監査し、保存座標からbest/lastを全24runで完全再構成した。入力親と凍結依存ソースのSHA256も一致。','','全runは同じvalidation5000例を再利用する。初期化seedを変えても未使用評価集合にはならない。E62/E66の同じ親再利用、3組という少数、時間計測によるstep差、E128で見られた微小精度差の数値感度に留意する。公式testは0。今回の通常chunk256評価の別形状再評価や例別CE分解は実施していない。','','一次結果：`tdt_mnist/results/e131-v60-20260924/summary.json`、`INTEGRITY_AUDIT.json`、各系列の全step・checkpoint・CSV、共通親・ソース・計画・ZIP/SHA256。','','![固定終端とCE-bestの精度差](../tdt_mnist/results/e131-v60-20260924/recheck_deltas.png)']
 report=B/'doc/TDT-v6.0_E131_精度CE分離再確認.md';report.write_text('\n'.join(lines)+'\n');(R/'README.md').write_text('\n'.join(lines)+'\n')
 fig,ax=plt.subplots(figsize=(8,4),layout='constrained');x=np.arange(4);ds=s['decisions'];ax.bar(x-.18,[d['means']['last']['accuracy_pp'] for d in ds],.36,label='Fixed 30s terminal');ax.bar(x+.18,[d['means']['best']['accuracy_pp'] for d in ds],.36,label='CE-best');ax.set_xticks(x,[f"E{d['family']}" for d in ds]);ax.set_ylabel('Mean paired accuracy difference (pp)');ax.axhline(0,color='black',lw=.8);ax.axhline(.1,color='grey',ls='--',lw=.8);ax.legend();fig.savefig(R/'recheck_deltas.png',dpi=180);plt.close(fig)
 (R/'FINAL_STATUS.json').write_text(json.dumps(dict(status='complete',runs=24,precision_passed=passed,long_training_started=False,test_evaluations=0,adopted=False),indent=2)+'\n')
 src=R/'analysis_sources';src.mkdir(exist_ok=True)
 for n in ['report_v60_e131.py','package_v60_e131.py']:shutil.copy2(H/n,src/n)
 shutil.copy2('/tmp/e131-run.log',R/'run.log')
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(B)):sha(p) for p in files};(R/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(R/'archive_manifest.json');archive=B/'doc/TDT-v6.0_E131_実験データ.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(B))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n');print('Report and all archive CRC/SHA256 verified')
if __name__=='__main__':main()
