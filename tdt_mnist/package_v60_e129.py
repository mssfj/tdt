"""Package the completed E129 reset/carry comparison."""
import hashlib,json,shutil,zipfile
from pathlib import Path
H=Path(__file__).resolve().parent;B=H.parent;R=H/'results/e129-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 s=read(R/'summary.json');assert s['status']=='complete' and read(R/'INTEGRITY_AUDIT.json')['passed'];records=s['records']
 lines=['# E129：統計resetは後半比較を不利にしたか','','2026-09-24。E71 seed0 CE-bestの同一コード・scaleから、E126の3方式を統計reset/carryの2条件で各30秒比較した。独立初期化の比較ではなく、同一親の条件付き再開実験。test利用なし。','','**resetは更新軌跡に影響するが、後半比較の未達を一律に説明する結果ではなかった。** 終端では標準RMSと同batch方式が継承で改善する一方、別batch方式は悪化。固定64更新では3方式とも継承側のCEが悪かった。主指標のCE-best精度は6条件とも97.64%で変わらず、別batch継承のbest CEだけが親より約0.00000463低かった。精度改善の事前基準未達のため追加確認・長時間延長なし。','','## 条件','','rms、同batch通常FP32再順位付け、別batch通常FP32再順位付けの3方式。carryは保存された全16層の一次・二次EMAとt=653をそのまま復元し、bias補正を継続。resetは全統計0/t0。B8192、radius .01、beta .9/.99、選択Sと独立guard Gは共通。同じデータ/候補乱数を使用。親の乱数位置や層位置を継続した完全resumeではない。','','5秒間隔のvalidation CE最小checkpoint（親含む）を主評価とし、終端と固定step64も保存。step64評価は主選択にも含む。準備・監査は時計外、学習中の評価・保存は時計内。追加評価があるためE126の同名resetと実行回数・評価時刻は同一ではない。条件間の比較はE129内で行う。','','## CEで選んだbestと終端','','|データ順|方式|統計|best精度|best CE|best step|終端精度|終端CE|steps|採択|','|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in records:lines.append(f"|{r['seed']}|{r['mode']}|{r['statistics']}|{r['best']['accuracy']*100:.2f}%|{r['best']['loss']:.9f}|{r['best_step']}|{r['last']['accuracy']*100:.2f}%|{r['last']['loss']:.9f}|{r['steps']}|{r['accepted']}|")
 lines+=['','## 固定64更新の比較','','同じデータ順ではstep64まで同じbatch系列・同じ層順。統計によって提案と採択が変わるため、モデル軌跡は途中から異なる。以下はcarry−reset（精度はpp、CEは負が改善）。','','|データ順|方式|step64精度差pp|step64 CE差|best精度差pp|best CE差|終端精度差pp|終端CE差|','|---:|---|---:|---:|---:|---:|---:|---:|']
 comparisons=[]
 for seed in sorted(set(r['seed'] for r in records)):
  for mode in ['rms','exact_same','exact_independent']:
   pair=[r for r in records if r['seed']==seed and r['mode']==mode]
   if len(pair)!=2:continue
   a=next(r for r in pair if r['statistics']=='reset');b=next(r for r in pair if r['statistics']=='carry');d={}
   for point in ['step64','best','last']:
    d[point]=None if a[point] is None or b[point] is None else {'accuracy_pp':100*(b[point]['accuracy']-a[point]['accuracy']),'ce_delta':b[point]['loss']-a[point]['loss']}
   comparisons.append(dict(seed=seed,mode=mode,**d));cells=[]
   for point in ['step64','best','last']:cells+=['欠測','欠測'] if d[point] is None else [f"{d[point]['accuracy_pp']:+.3f}",f"{d[point]['ce_delta']:+.9f}"]
   lines.append(f"|{seed}|{mode}|"+'|'.join(cells)+'|')
 lines+=['','64更新は16層を4巡するため、resetの各層tは4、carryは657となる。resetはこの時点でも短い履歴で候補を作っている。固定64更新の標準RMSではcarryの精度は高いがCEはわずかに悪化し、同batch方式ではcarryの精度・CEとも悪化した。したがって、resetが常に不利であるとは言えず、終端だけの比較にも依存する。','','## 判断','',''+('初回の事前基準を満たした方式：'+', '.join(s['eligible']) if s['eligible'] else '3方式とも、carryが同方式resetより高精度・低CEかつ親より+0.04pp以上・低CEという事前基準は満たさなかった。追加データ順・長時間延長は行っていない。'),'','本比較が測るのは「後半の同じ保存コードから統計を捨てるか残すか」の総効果である。統計継承で提案・採択が変わる影響を含む。短時間・単一親なので、不採択からresetが無害であることや統計的同等性を証明しない。また、carryで局所的に改善があっても最終精度改善とはしない。','','過去E105でも同じE71親の標準rms carry/resetはいずれもCE-best精度97.64%、CE0.076370007だった。今回の結果と合算せず、補助的な履歴として参照する。E123はE122親であり、本結果だけで行正規化比較へのreset影響を除外できない。全ての過去後半実験が公平だったという結論にはしない。','','## 監査・費用','','全16層の通常数値監査後、carryは保存tensor/tの完全一致と次のEMA更新のNumPy参照一致を確認し、統計を再復元して開始。初期checkpointに統計を保存。全stepで変更座標・値を記録し、別実装でrmsを含む全方式のbest/step64/lastを完全再構成。初期統計、最終t=初期t+層別提案回数、固定scale、合法隣接遷移、S選択/G採否、CE checkpoint選択、workを監査した。','','|run|学習時計秒|準備秒|監査秒|','|---|---:|---:|---:|']
 for r in records:lines.append(f"|{r['run']}|{r['seconds']:.3f}|{r['preparation_seconds']:.3f}|{r['audit_seconds']:.3f}|")
 lines+=['','親学習費用3765.13秒は別途必要。実行順はrms reset/carry、同batch carry/reset、別batch reset/carry。速度差・時間順序の影響を完全除去したものではない。主推論評価は従来のchunk256。E128で確認した微小精度差の数値感度を踏まえ、小さい差を頑健な優位と解釈しない。','','一次結果：`tdt_mnist/results/e129-v60-20260924/`。計画`E129_STATISTICS_RESET_PROTOCOL.md`、依存ソース、checkpoint、全step、比較JSON、監査、ZIP/SHA256を保存。']
 (R/'comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n')
 report=B/'doc/TDT-v6.0_E129_後半統計reset比較.md';report.write_text('\n'.join(lines)+'\n');(R/'README.md').write_text('\n'.join(lines)+'\n')
 (R/'FINAL_STATUS.json').write_text(json.dumps(dict(status='complete',runs=len(records),test_evaluations=0,adopted=False,eligible=s['eligible']),indent=2)+'\n')
 a=R/'analysis_sources';a.mkdir(exist_ok=True)
 for name in ['report_v60_e129.py','package_v60_e129.py']:shutil.copy2(H/name,a/name)
 shutil.copy2('/tmp/e129-run.log',R/'run.log')
 inp=R/'inputs';inp.mkdir(exist_ok=True);parent=read(H/'E126_PARENT.json');assert sha(Path(parent['path']))==parent['sha256'];shutil.copy2(parent['path'],inp/'parent.pt');shutil.copy2(B/'doc/TDT-v6.0_E105_後半統計引継ぎ正規化.md',inp/'E105_report.md')
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(B)):sha(p) for p in files};(R/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(R/'archive_manifest.json')
 archive=B/'doc/TDT-v6.0_E129_実験データ.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(B))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
 archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n');print('Archive CRC and all SHA256 verified')
if __name__=='__main__':main()
