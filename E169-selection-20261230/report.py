"""Offline integrity check, ranking replay, and exploratory layer choice."""
import csv,io,math,statistics
import numpy as np
from common import ROOT,PLAN,read,save,sha,key,BLOCKED,sources
from selection import losses,rank

def verify(root,item,fixture=False):
    path = root/key(item)
    done = read(path/'done.json')
    if set(done['hashes'])!={'frozen.json','proposal.npz','A.npy','oracle.json'}:
        raise ValueError('Missing evidence')
    for name,h in done['hashes'].items():
        if sha(path/name)!=h:
            raise ValueError('Integrity failure '+str(path/name))
    f = read(path/'frozen.json')
    if tuple(f['item'])!=item or f['fixture']!=fixture:
        raise ValueError('Wrong unit')
    n = len(f['edges'])
    d = np.load(path/'A.npy',allow_pickle=False)
    a = d.sum(1).tolist()
    if d.shape!=(n,1024) or not np.isin(d,[-1,0,1]).all() or read(path/'oracle.json')!=dict(A=a,count=n):
        raise ValueError('Incomplete audit')
    if (len(f['P'])!=256 or len(f['A'])!=1024 or len(set(f['P']+f['A']))!=1280 or
        len(set(map(tuple,f['edges'])))!=n or n>256 or n%2):
        raise ValueError('Bad pool/split')
    for j,(l,v,u,s) in enumerate(f['edges']):
        if l!=item[2] or v not in f['receivers'] or s!=(-1,1)[j%2] or f['edges'][j-j%2][:3]!=[l,v,u]:
            raise ValueError('Edge pair')
    if n<=16:
        if f['choices']!={'all':list(range(n))}:
            raise ValueError('Incomplete passthrough')
        return f,done,a
    if sorted(f['order'])!=list(range(n)) or f['choices']['S']!=f['order'][:16]:
        raise ValueError('S order')
    groups = {'s64','s128','active','random'} | ({'all'} if item[2]==15 else set())
    expected = {'S'}|{f'{g}/{b}/{m}' for g in groups for b in ('boundary','stratified','P')
                      for m in ('mean','J','cover')}
    if set(f['choices'])!=expected:
        raise ValueError('Missing arm')
    with np.load(path/'proposal.npz',allow_pickle=False) as obs:
        for b,design in f['design'].items():
            matrix = obs[b]
            size = 256 if b=='P' else 64
            if matrix.shape!=(n,size) or len(set(design['ix']))!=size:
                raise ValueError('Bad sample')
            w = np.asarray(design['weights'])
            blocks = list(map(np.asarray,design['blocks']))
            if not np.isclose(w.sum(),1) or sorted(np.concatenate(blocks))!=list(range(size)):
                raise ValueError('Bad weights')
            if b!='P' and int((matrix!=obs['P'][:,design['ix']]).sum())!=f['shape'][b]['mismatch']:
                raise ValueError('Shape mismatch count')
            for group in groups:
                ids = f['subsets'][group]
                want = min(n,dict(s64=64,all=n).get(group,128))
                if len(set(ids))!=want or len(ids)!=want or not set(ids)<=set(range(n)):
                    raise ValueError('Bad shortlist')
                for m in ('mean','J','cover'):
                    if rank(matrix,ids,w,blocks,m,f['seed']+4)!=f['choices'][f'{group}/{b}/{m}']:
                        raise ValueError('Ranking replay')
    return f,done,a

def rows_for(item,f,done,a,fast):
    t = done['times']
    for name,choice in f['choices'].items():
        elapsed = t['shared']
        subset = list(range(len(a)))
        eligible = False
        if name=='S':
            elapsed += t['S']
        elif name!='all':
            g,b,m = name.split('/')
            subset = f['subsets'][g]
            kind = 'fast_' if item[2]==15 and fast else 'ordinary_'
            elapsed += t['generation']+t['design']+t['slice_'+b]+t[kind+b]+t[name]
            if g!='all':
                elapsed += t['S']
            eligible = (g!='s64' and b!='P') if item[2]!=15 else (g=='all' and b=='P')
        yield dict(unit=key(item),layer=item[2],n=len(a),method=name,eligible=eligible,
                   seconds=elapsed,unit_seconds=done['elapsed'],audit_A=t['audit_A'],
                   proposal_peak=done['proposal_peak'],audit_peak=done['audit_peak'],
                   **losses(a,subset,choice))

def choose(rows):
    out = {}
    for l in (1,7,13,15):
        group = [r for r in rows if r['layer']==l and r['eligible']]
        stats = []
        for name in sorted({r['method'] for r in group}):
            sub = [r for r in group if r['method']==name]
            times = sorted(r['seconds'] for r in sub)
            stats.append((statistics.mean(r['miss'] for r in sub),statistics.mean(times),name,
                          1.2*times[math.ceil(.95*len(times))-1],len(times)))
        if stats:
            loss,seconds,name,limit,n = min(stats)
            ref = [r['miss'] for r in rows if r['layer']==l and r['method']=='S']
            out[str(l)] = dict(method=name,n=n,mean_miss=loss,S_miss=statistics.mean(ref),
                               mean_seconds=seconds,deadline_seconds=limit)
    return out

def report(root):
    if not (root/'budget.json').exists():
        print('No exploration ledger. UNDETERMINED.',BLOCKED)
        return
    book = read(root/'budget.json')
    if book['source']!=sources():
        raise ValueError('Different sources')
    data = [(i,*verify(root,i)) for i in PLAN if (root/key(i)/'done.json').exists()]
    fast = any(f['cache'] for _,f,_,_ in data) and not any(
        c['d_mismatch'] for _,f,_,_ in data for c in f['cache'].values())
    rows = [r for i,f,d,a in data for r in rows_for(i,f,d,a,fast)]
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        save(root/'summary.csv',buf.getvalue())
    selected = choose(rows) if len(data)==len(PLAN) else {}
    status = dict(completed=len(data),planned=len(PLAN),confirmation_completed=0,
                  confirmation_planned=24,verdict='UNDETERMINED',reason=BLOCKED,
                  charged_seconds=sum(t['charged'] for t in book['attempts']),
                  cache_eligible_observed=fast,exploratory=selected,
                  excluded=[key(i) for i,f,d,a in data if len(a)<=16],
                  shapes={key(i):f['shape'] for i,f,d,a in data},
                  cache={key(i):f['cache'] for i,f,d,a in data})
    save(root/'report.json',status)
    lines = ['# E169 固定親診断',f'探索 {len(data)}/12、確認 0/24。最終判定は未判定。',BLOCKED,
             f"探索計上 {status['charged_seconds']:.3f} 秒。全候補A監査済みの完了単位のみ集計。",
             '層別の探索選定（12件未完なら保留）','',
             '|層|方式|件数|A取り逃し|S取り逃し|平均秒|固定制限秒|',
             '|---|---|---|---|---|---|---|']
    for l,r in selected.items():
        lines.append('|{}|{method}|{n}|{mean_miss:.4f}|{S_miss:.4f}|{mean_seconds:.5f}|{deadline_seconds:.5f}|'.format(l,**r))
    lines += ['','選抜対象外 '+str(status['excluded']),
              '形状差・高速計算照合は report.json、全方式の分解は summary.csv を参照。']
    save(root/'REPORT.md','\n\n'.join(lines[:5])+'\n'+'\n'.join(lines[5:])+'\n')
    print('\n'.join(lines))

if __name__=='__main__':
    report(ROOT)
