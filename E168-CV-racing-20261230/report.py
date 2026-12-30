import csv,json,hashlib,statistics,itertools
from pathlib import Path
from collections import Counter
mean=statistics.mean
def read(f):return json.loads(Path(f).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cfg=read('config.json')
for name,h in read('manifest.json').items():
    assert sha(Path('/tmp/e168cp',name) if name.endswith('.pt') else Path(name))==h
rows=[]
flat=[]
for path in sorted(Path('results').glob('*-*-*')):
    if (path/'missing.json').exists(): continue
    if read(path/'status.json')['state']!='complete': continue
    row=read(path/'row.json')
    rows.append(row)
    ids=read(path/'ids.json')
    assert len(set(ids['P']+ids['C']+ids['A']))==1344
    assert sorted(ids['order'])==list(range(256))
    assert len(set(map(tuple,ids['edges'])))==256
    frozen=read(path/'frozen.json')
    assert (path/'frozen.json').stat().st_mtime_ns<=(path/'oracle.csv').stat().st_mtime_ns
    with (path/'oracle.csv').open() as f:
        oracle=list(csv.DictReader(f))
    assert len(oracle)==256
    gains=[int(float(x['A'])) for x in oracle]
    for m,ix in frozen['choices'].items():
        assert len(set(ix))==16
        metrics=row['methods'][m]
        assert max(gains)-max(gains[i] for i in ix)==metrics['miss']
        method=m.split('_')[0]
        timing=row['timing'].get(method,{})
        flat.append(dict(stage=row['stage'],seed=row['seed'],layer=row['layer'],method=m,
            pool_best=max(gains),**metrics,variance32=row['variance'].get(method,[None])[0],
            full_seconds=timing.get('seconds'),wall_stage=timing.get('wall_stage'),
            oracle_P=row['oracle_P'],oracle_A=row['oracle_A'],peak_bytes=row['proposal_peak_bytes']))
    for m,stages in frozen['stages'].items():
        prev=set(range(256))
        for n,stage in zip(cfg['keep'],stages):
            assert len(set(stage['ids']))==n and set(stage['ids'])<prev
            prev=set(stage['ids'])
        valid=[x for x in stages if x['seconds']<=cfg['wall']]
        assert frozen['choices'][m+'_wall']==(valid[-1]['ids'][:16] if valid else frozen['choices']['R'])
with open('summary.csv','x') as f:
    if flat:
        w=csv.DictWriter(f,fieldnames=flat[0])
        w.writeheader()
        w.writerows(flat)
elapsed=int(Path('gpu-end.txt').read_text())-int(Path('gpu-start.txt').read_text())
elapsed+=int(Path('resume-end.txt').read_text())-int(Path('resume-start.txt').read_text())
rc=int(Path('resume-exit.txt').read_text())
done=rc==0 and len(rows)==44
lines=['# E168-CV-racing-20261230 固定親診断','',
       f'{"完了" if done else "未完"}　{len(rows)}/44単位。初回終了コード1、再開終了コード {rc}。GPUコマンドは秒単位の差で事前確認4秒、本体{elapsed}秒、合計約{elapsed+4}/1800秒。',
       '初回中期0層15で候補不足のassert。固定M8でzero128本未満の中後期層15全6件と中期2層13を欠測とした。探索は観測単位のseed別平均を等重みとした参考値。独立確認は8件で判定。詳細はAMENDMENT.md。', 
       '初期0–4とE157中後期0–2が計画対象。3,4の中後期は未実施。親の更新・採択・公式テストなし。',
       'E157はarchive-019のpart089と006のみを範囲取得。メタデータ、part、親6件のSHA256を検証。全ZIPの再構築なし。','']
def avg(data,fn):
    return mean(mean(fn(r) for r in data if r['seed']==s) for s in sorted(set(r['seed'] for r in data)))
def rate(b,c):return 1-c/b if b else None
def pct(x):return f'{100*x:.2f}%' if x is not None else '未定義'
for label,data,target in [('探索',[r for r in rows if r['seed']<3],36),('独立確認',[r for r in rows if r['seed']>=3],8)]:
    if not data: continue
    lines+=['## '+label+f'（{len(data)}/{target}）','',
            '|方式|初段分散|A取り逃し|1秒取り逃し|初段未完数|通常提案秒|','|---|---:|---:|---:|---:|---:|']
    def miss(m):return avg(data,lambda r:r['methods'][m]['miss'])
    def var(m):return avg(data,lambda r:r['variance'][m][0])
    for m in ['plain','fixed','cv','F','S','R']:
        if not all(m in r['methods'] for r in data):continue
        t=f"{avg(data,lambda r:r['timing'][m]['seconds']):.4f}" if m!='R' else '—'
        v,w,k='—','—','—'
        if m in data[0]['variance']:
            v=f'{var(m):.8g}'
            w=f"{miss(m+'_wall'):.4f}"
            k=sum(r['timing'][m]['wall_stage']==0 for r in data)
        lines.append(f'|{m}|{v}|{miss(m):.4f}|{w}|{k}|{t}|')
    a,b=rate(var('plain'),var('cv')),rate(miss('plain_wall'),miss('cv_wall'))
    lines+=['',f'校正ゲート付きの分散削減率 {pct(a)}、1秒取り逃し削減率 {pct(b)}。']
    if label=='独立確認':
        verdict='保留' if len(data)!=8 else ('支持' if all(x is not None and x>=.10 for x in [a,b]) else '棄却')
        lines+=['主仮説の規定判定は'+verdict+'。']
    lines+=['']
if rows:
    lines += ['## 測定上の制限','',
      '1秒で初段未完なら共通Rに戻る。双方未完の単位は制御変量の同時間性能を識別できない。通常提案の結果は同時間仮説の代用に使わない。独立確認は2 seedのみ。勝者の推定値に不偏性を仮定しない。',
      f"段別形状と固定B256でのd不一致は3方式合計 {sum(x['d_mismatch'] for r in rows for x in r['shape'].values())}/{len(rows)*3*17408}件。CE差の最大絶対ずれは {max(x['max_ce_delta'] for r in rows for x in r['shape'].values()):.6g}。分散は固定形状の母集団に対する設計分散。",
      f"最大割当VRAMは提案 {max(r['proposal_peak_bytes'] for r in rows)/2**20:.1f} MiB、監査 {max(r['oracle_peak_bytes'] for r in rows)/2**20:.1f} MiB。同期監査合計はP {sum(r['oracle_P'] for r in rows):.2f}秒、A {sum(r['oracle_A'] for r in rows):.2f}秒。",
      '共有準備とRの生成は各方式の時計外。summary.csvのfull_secondsはwall行でも通常実行全体。各単位のfrozen.jsonに各段の同期時刻と提出、oracle.csvに全候補の真値、row.jsonに精度指標と費用を保存。']
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
