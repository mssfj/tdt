"""Report and archive the audited E128 diagnostic."""
import hashlib,json,shutil,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent; R=H/'results/e128-v60-20260924'; B=H.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert read(R/'INTEGRITY_AUDIT.json')['passed']
 e=read(R/'endpoint_decomposition.json'); c=read(R/'candidate_decomposition.json'); s=read(R/'summary.json')
 names={'e71_last':'E71 best→last','e122_last':'E122 best→last','e126_rms_last':'E126 RMS','e126_exact_same_last':'E126 同batch','e126_exact_independent_last':'E126 別batch'}
 lines=['# E128：CE改善と正解化・誤分類化','','2026-09-24。E127の保存例別CE・予測を使う事後診断。5終端比較×train/validationと、選択済み非ゼロ候補74件（採択16件）を全件解析した。新規学習・モデル評価・test利用は0。','','**CE低下は正解化だけから生じていない。正誤が変わらない例の損失低下と、正解化・誤分類化の損失変化が相殺されるため、CE低下と精度改善は一致しない。** ただしE126別batch終端のtrain誤分類数差は評価chunkで符号が変わり、「精度が悪化した」という微小差は頑健でない。','','## 分解方法','','ΔCE=CE(after)−CE(before)。負が改善。CC=正解維持、WC=誤→正、CW=正→誤、WW=誤分類維持。群の寄与は群内CE差の和を全例数Nで割った値であり、4群の和が全体ΔCEになる。誤分類数差=CW件数−WC件数。WWは別の誤答へ変わる場合も含む。','','CE=−log p(真のラベル)。正誤は最大確率クラスで決まるため、CEだけからクラス間marginや最大クラスの確信度は分からない。ここではその機序を断定しない。主評価は従来と同じ256例chunk、全trainのみ保存済み8192例chunkでも感度確認した。','','## 固定終端の分類遷移','','E126の親は共通のE71 best。train50,000例、validation5,000例。','','|比較|split|正解化WC|誤分類化CW|誤分類数差|ΔCE|','|---|---|---:|---:|---:|---:|']
 for r in e:
  d=r['canonical'];g=d['groups'];lines.append(f"|{names[r['after']]}|{r['split']}|{g['WC']['n']}|{g['CW']['n']}|{d['error_delta']:+d}|{d['ce_delta']:+.9f}|")
 lines+=['','E71/E122のtrainでは正解化が誤分類化を上回り、CEと精度がともに改善した。一方validationはE71で19例ずつ入れ替わり、正解数は同じでもCEが悪化。E122では20例正解化・23例誤分類化した。bestはvalidation CEで選択されているため、このbest→last比較から汎化悪化の原因を確定しない。','','## 別batch方式：何がCEを下げたか','','|群|train件数|train ΔCE寄与|validation件数|validation ΔCE寄与|','|---|---:|---:|---:|---:|']
 train=next(r for r in e if r['after']=='e126_exact_independent_last' and r['split']=='train'); val=next(r for r in e if r['after']=='e126_exact_independent_last' and r['split']=='validation')
 for k,label in [('CC','正解維持'),('WC','正解化'),('CW','誤分類化'),('WW','誤分類維持')]:
  a=train['canonical']['groups'][k];b=val['canonical']['groups'][k]; lines.append(f"|{label}|{a['n']}|{a['contribution']:+.9f}|{b['n']}|{b['contribution']:+.9f}|")
 lines+=['','trainの正解化29例のCE改善は−0.000070082、誤分類化31例の悪化は+0.000056317。件数では誤分類化が多くても、1例当たりのCE変化量が違うため、この2群の純寄与も負になる。さらに正解維持−0.000111249と誤分類維持−0.000081027が加わり、全体は−0.000206042となった。正誤不変群でも全例が改善したわけではなく、正解維持49,541例のうちCE低下24,506例・増加24,950例・同値85例である。WW399例中2例は別の誤答へ変わった。','','改善分を正の量として合計すると0.001491316、悪化分は0.001285274で、大きく相殺している。改善量上位500例（trainの1%）が全改善量の63.38%、上位50例（0.1%）が15.83%を占める。これは改善量で事後に並べた集中の記述で、純ΔCEに対する割合や新しい選択規則ではない。更新前CE上位1%の500例の純寄与は−0.000159321。','','validationではWWの寄与は改善しているが、CCの悪化+0.000315037と正解化/誤分類化の収支が上回り、全体CEは+0.000201567。trainの改善が同じ形でvalidationに移ってはいない。','','## 個別候補：CE改善と誤分類数の対応','','以下は主chunk256の全train。数値近傍は±1e−7、74候補には主形状の近傍0件。棄却候補は各時点の反実仮想であり合計して学習結果を予測できない。','','|方式|採否|CE分類|誤分類減|同数|誤分類増|','|---|---|---|---:|---:|---:|']
 for mode,label in [('exact_same','同batch'),('exact_independent','別batch')]:
  for accept,al in [('accepted','採択'),('rejected','棄却')]:
   for ce,cl in [('improving','改善'),('worsening','悪化')]:
    a=s['counts'][mode][accept]['canonical'][ce];lines.append(f"|{label}|{al}|{cl}|{a['fewer']}|{a['equal']}|{a['more']}|")
 lines+=['','別batch採択7件は全てCE改善だが、誤分類減3・同数1・増3。同batchもCE改善採択5件のうち1件は誤分類増。逆に棄却候補にはCEが悪化しながら誤分類数が減るものもある。平均CEによる採否と0–1誤分類数による採否は異なる目的である。候補は同一軌跡に依存しており、独立標本として有意差検定はしていない。','','## 数値感度：微小な精度差は留保する','','|比較|chunk256 ΔCE|chunk8192 ΔCE|chunk256 誤分類差|chunk8192 誤分類差|','|---|---:|---:|---:|---:|']
 for r in e:
  if r['split']!='train':continue
  a,b=r['canonical'],r['alternate'];lines.append(f"|{names[r['after']]}|{a['ce_delta']:+.9f}|{b['ce_delta']:+.9f}|{a['error_delta']:+d}|{b['error_delta']:+d}|")
 lines+=['','**E126別batch終端は、chunk256では29例正解化・31例誤分類化（+2）、8192では33例正解化・30例誤分類化（−3）。** E127の「train誤分類2例増」は主評価形状での値として正しいが、形状に頑健な精度悪化とは言えない。両形状でCE低下と正誤不変群の改善寄与は残る。','','候補74件中、CE改善/近傍/悪化の分類が変わるものは3件、誤分類数差の減/同数/増が変わるものは14件。別batch採択7件の内訳は8192では誤分類減4・同数1・増2。step13（誤分類+5/+5）、step47（+5/+4）は両形状でCE改善・誤分類増なので、CE低下と精度改善の不一致そのものは形状を変えても残る。A8を含むモデルの評価数値感度を考慮し、小さい分類差から方式の優劣を決めない。validationの別形状評価は今回実施していない。','','## 次の実験に向けた整理','','CEのみのguard改善では最終精度向上を保証できないことを、寄与の内訳まで確認できた。次に採否則を比較するなら、CE差と正解化/誤分類化を同時に記録し、固定評価形状での再現性を確認する必要がある。誤分類数は離散的で小差が不安定なため、直ちに誤分類数だけのguardへ置換する根拠にもならない。クラス間marginの保存を伴う独立の事前固定実験が、境界付近の入れ替わりと真ラベル確率の変化をさらに切り分ける候補となる。本実験では新方式の採択や最終精度改善は主張しない。','','## 監査と保存','','E127のmanifestに対して入力91ファイルのSHA256を照合して複製。別実装で163組（主/別形状）の群件数・寄与・正負件数・誤分類数差を再計算し、E127と一致。両方式・両形状で、実採択更新のCE差/誤分類数差の和が終端差と一致した。途中で群所属が変わるので群別寄与の和を終端群と同一視しない。集計約2.1秒（CPU、監査・報告・包装を除く）。単一seed、Sが選択した非ゼロ候補のみ。trainは選択/guardデータを含み、未知母集団の効果ではない。','','全群の正負変化量・CE符号と分類遷移の交差・改善集中・更新前高CE群は`endpoint_decomposition.json`、`candidate_decomposition.json`、`decomposition.csv`に保存。`inputs/`で元配列を同梱し、`sources/`・`INTEGRITY_AUDIT.json`・事前分解計画・ZIP/SHA256を保存した。','','![CE寄与と候補の誤分類差](../tdt_mnist/results/e128-v60-20260924/ce_transitions.png)']
 report=B/'doc/TDT-v6.0_E128_CE改善と分類遷移.md';report.write_text('\n'.join(lines)+'\n');(R/'README.md').write_text('\n'.join(lines)+'\n')
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained'); ks=['CC','WC','CW','WW']; x=np.arange(4)
 for offset,r,label in [(-.18,train,'Train'),(.18,val,'Validation')]:axes[0].bar(x+offset,[r['canonical']['groups'][k]['contribution'] for k in ks],.36,label=label)
 axes[0].set_xticks(x,ks);axes[0].set_ylabel('Contribution to mean CE change');axes[0].legend();axes[0].axhline(0,color='black',lw=.7);axes[0].set_title('E126 independent: parent to last')
 for mode,marker in [('exact_same','o'),('exact_independent','s')]:
  rows=[r for r in c if r['mode']==mode and r['accepted']];axes[1].scatter([r['canonical']['ce_delta'] for r in rows],[r['canonical']['error_delta'] for r in rows],marker=marker,label=mode.replace('exact_',''))
 axes[1].axhline(0,color='black',lw=.7);axes[1].axvline(0,color='black',lw=.7);axes[1].set_xlabel('Full-train CE change');axes[1].set_ylabel('Error count change');axes[1].legend();axes[1].set_title('16 accepted updates, chunk 256')
 fig.savefig(R/'ce_transitions.png',dpi=180);plt.close(fig)
 s['status']='complete';(R/'summary.json').write_text(json.dumps(s,indent=2)+'\n');(R/'FINAL_STATUS.json').write_text(json.dumps({'status':'complete','endpoint_pairs':10,'candidates':74,'audit_passed':True,'new_training':0,'new_model_evaluations':0,'test_evaluations':0},indent=2)+'\n')
 for name in ['audit_v60_e128.py','package_v60_e128.py']:shutil.copy2(H/name,R/'sources'/name)
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.name!='archive_manifest.json')+[report];manifest={str(p.relative_to(B)):sha(p) for p in files};(R/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(R/'archive_manifest.json')
 archive=B/'doc/TDT-v6.0_E128_実験データ.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(B))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
 archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n');print('Report, archive CRC and all SHA256 verified')
if __name__=='__main__':main()
