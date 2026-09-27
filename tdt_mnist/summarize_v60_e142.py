"""Post-measurement interpretation of E142 frozen candidate panels; no new evaluations."""
from pathlib import Path
import hashlib,shutil
import numpy as np
import diagnose_v60_e142 as e
r=e.R
assert e.read(r/'FINAL_STATUS.json')['status']=='complete' and e.read(r/'INTEGRITY_AUDIT.json')['passed']
panel=e.read(r/'first16_candidates.json');summary=e.read(r/'summary.json');additional=[]
for mode in e.MODES:
 rr=[a for a in panel if a['mode']==mode];positive=[a for a in rr if a['train']['256']['correct_gain']>0]
 additional.append(dict(mode=mode,filter='primary train correct_gain > 0; descriptive post-measurement subset',positive=e.aggregate(positive),all_train_gain_range=[min(a['train']['256']['correct_gain'] for a in rr),max(a['train']['256']['correct_gain'] for a in rr)],all_validation_gain_range=[min(a['validation']['256']['correct_gain'] for a in rr),max(a['validation']['256']['correct_gain'] for a in rr)]))
e.dump(r/'positive_panel_description.json',dict(exploratory=True,does_not_change_protocol_or_adoption=True,groups=additional))
src=r/'analysis_sources';src.mkdir();shutil.copy2(Path(__file__),src/Path(__file__).name);e.dump(r/'analysis_source_hashes.json',{p.name:e.sha(p) for p in src.iterdir()})
body='''
## 結果の解釈

全train改善を確認して採択した54件のうち、検証改善15件（27.8%）、同数18件（33.3%）、悪化21件（38.9%）。train正解数差は合計+146、検証は−6だった。両評価形状でtrain改善する46件に限定しても、検証改善14件・同数14件・悪化18件で、単なるtrain判定の形状依存だけでは説明できない。

採否だけ全train（full_guard）のPearsonは主形状0.405、別形状0.055。選択も全train（full_accuracy）は主形状0.005、別形状0.280。54件併合の主形状Pearson0.180・Spearman0.122は弱く、方式別/形状別に安定しない。train改善幅をそのまま検証改善の強い予測量として使う根拠は得られなかった。

主形状の改善幅binでは、full_guardの3〜4例増は検証改善5/10、5例以上増は2/3。一方full_accuracyの3〜4例増は2/8、5例以上増は0/3。後者は同数2・悪化1。大きめのtrain改善を選べばよいという規則の再現性は示されず、特に5例以上binは各3件しかない。

train50000例で1例改善は+.002ppだが、検証5000例では1例が.02ppとなる。そのため単一更新の検証「同数」は、未知母集団で改善がない証拠ではない。親や検証集合の使い回し・系列内依存・少数例の揺らぎがあり、過学習という特定原因の確定や真の汎化劣化の証明とは扱わない。

## 全候補の高相関をどう読むか（追加の記述集計）

未選択候補を含む初回16試行パネルではPearsonが各方式0.936〜0.945と高い。しかしtrain−1614例・検証−130例という大幅悪化も含む広い範囲の相関であり、採用したい小幅改善候補の予測力とは区別する必要がある。結果確認後、主形状train差>0という自然な部分集合の記述集計を追加した（採用規則変更なし）。

|方式|train改善候補数|検証改善/同数/悪化|Pearson|Spearman|
|---|---:|---|---:|---:|
'''
for row in additional:
 a=row['positive'];body+=f"|{row['mode']}|{a['n']}|{a['validation_improve']}/{a['validation_equal']}/{a['validation_worse']}|{a['pearson']:.3f}|{a['spearman']:.3f}|\n"
body+='\nこの範囲でもtrain改善幅と検証改善幅の強い対応は見えない。全候補の大きな相関だけを採択の根拠にはできない。候補集合内のtrain判定不足はE141で抑えられたが、検証へ移る変更を作る/見極める課題は残っている。\n\n図：[PNG](../tdt_mnist/results/e142-v60-20260926/train_validation_transfer.png)、[PDF](../tdt_mnist/results/e142-v60-20260926/train_validation_transfer.pdf)。\n'
for p in [e.REPORT,r/'README.md']:p.write_text(p.read_text()+body)
p=Path('tdt_mnist/RESEARCH_STATUS_20260924.md');p.write_text('''## 最新状態：E142 train改善と検証改善の対応診断完了

2026-09-26、E141選択済み非stay414候補＋最初16試行全候補864件（重複パネル、合算しない）を診断。主対象full_guard/full_accuracy採択54件：検証改善15/同数18/悪化21、train正解差合計+146/検証−6。full_guard27件は9/9/9、train+79/検証+3、Pearson主.405/別.055。full_accuracy27件は6/9/12、train+67/検証−9、Pearson主.005/別.280。併合Pearson.180/Spearman.122。train改善幅を強い検証改善予測量として支持せず。

全候補のPearson .936〜.945はtrain−1614/検証−130例の大幅悪化も含む。追加記述のtrain改善候補に絞るとbatch/full_guard/full_accuracy各n55/54/31、Pearson .073/.241/−.092。過学習原因の確定ではなく、既使用3親・検証5000例・系列依存・分解能の限界がある。検証を採否に使わず学習/test/採用/長期移行なし。

初回は全評価終了後に空の棄却群のbin index型エラー。元のsources/FAILURE.jsonを保存、dtype=boolのみ修正しfinish_v60_e142.pyで保存データから復旧。recovery_sources/RECOVERY.jsonに記録。全監査・各run初回train/validation両形状再測定・ZIP/SHA検証通過、FINAL_STATUS completeが最終正本。FAILURE.jsonだけを見て再起動しない。

報告 doc/TDT-v6.0_E142_train改善と検証改善の対応.md、一次 results/e142-v60-20260926/、図PNG/PDF、候補CSVと予測保存。E137〜E142未コミット。ユーザーへ完了報告する。次実験は未登録。

'''+p.read_text())
p=Path('doc/tdt-v6-paper/README.md');p.write_text(p.read_text()+'\nE142完了：E141の414選択候補＋初回16試行全候補864件を診断（別パネル）。全train改善採択54件の検証改善15・同数18・悪化21、train正解差+146に対し検証−6。選択も全trainの27件では改善幅相関Pearson .005、採否だけ全train .405だが別形状 .055。全候補の高相関は大幅悪化を含む広範囲の集計で、小幅改善の予測力とは別。集計の空配列型エラーを保存データから修正復旧、元失敗記録保持、全監査/ZIP検証通過。新規学習/test/採用なし。[E142報告](../TDT-v6.0_E142_train改善と検証改善の対応.md)。\n')
e.archive();print('E142 interpretation saved; archive verified',flush=True)
