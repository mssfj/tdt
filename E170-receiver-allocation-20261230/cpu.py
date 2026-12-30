"""E170 CPU gate. Invoke from this directory."""
import sys,os,json,hashlib,csv,platform
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
E=Path('../E169-selection-20261230')
R=E/'results'
U=[f'{s}-0-{l}' for s in ('initial','middle','late') for l in (1,7,13)]
def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,separators=(",",":"),allow_nan=False)+'\n')
def check(b,msg):
    if not b: raise ValueError(msg)

def activity(fs):
    sys.path[:0]=[str(E),'../tdt_mnist']
    from worker import parent,cli,torch
    cli.configure()
    p=Path('../tdt_mnist/data/MNIST/raw/train-images-idx3-ubyte')
    check(sha(p)=='ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db','raw SHA')
    images=np.memmap(p,dtype='u1',mode='r',offset=16,shape=(60000,28,28))
    rates={}
    for unit,f in fs.items():
        stage,_,l=unit.split('-')
        net,_=parent(stage,0,'cpu')
        check(net.digest()==f['parent'],'parent digest')
        x=torch.tensor(images[f['P']]).float().unsqueeze(1)/255
        x=(torch.nn.functional.adaptive_avg_pool2d(x,(9,10))-.1307)/.3081
        h=net.forward(x.flatten(1),trace=True)['inputs'][int(l)]
        cnt=(h!=0).sum(0).tolist()
        v=[cnt[e[2]] for e in f['edges']]
        ids=list(dict.fromkeys(f['order'][:64]+sorted(range(len(v)),key=lambda i:-v[i])))[:128]
        rates[unit]=dict(counts=v,match=ids==f['subsets']['active'],parent=net.digest())
    dump('activity.json',dict(torch=str(torch.__version__),image_sha=sha(p),units=rates))
    failed=[k for k,x in rates.items() if not x['match']]
    check(not failed,'active order mismatch '+str(failed))
    return {k:x['counts'] for k,x in rates.items()}

def distinct(order):
    d={}
    for i in order: d.setdefault(i//2,i)
    return list(d.values())

def submit(f,j,rate=None):
    edges=f['edges']
    n=len(edges)//2
    for i in range(n):
        a,b=edges[2*i:2*i+2]
        check(a[:3]==b[:3] and [a[3],b[3]]==[-1,1],'edge signs')
    check(len(set(tuple(e[:3]) for e in edges))==n,'duplicate')
    order=distinct(f['order'])
    if n<=16: return {'excluded':[order]}
    groups=[[i for i in order if edges[i][1]==v] for v in f['receivers']]
    def fill(ids):
        used={i//2 for i in ids}
        while len(ids)<16:
            for g in groups:
                i=next((i for i in g if i//2 not in used),None)
                if i is not None and len(ids)<16:
                    ids.append(i)
                    used.add(i//2)
        return ids
    d=dict(legacy=[f['choices']['S']],fair=[order[:16]],
           mixed=[fill(distinct(sorted(f['subsets']['random']))[:16])],
           S2=[fill([i for g in groups for i in g[:2]])])
    check(d['legacy'][0]==f['order'][:16],'legacy')
    if rate is not None:
        d['active1']=[fill([g[0] for g in groups if g]+[
            min(g[1:],key=lambda i:(-rate[i],i//2)) for g in groups if len(g)>1])]
    a,b=[np.random.default_rng(1700000+10*j+k) for k in range(2)]
    d['uniform']=[(2*a.choice(n,16,replace=False)+a.integers(2,size=16)).tolist() for _ in range(1000)]
    d['random1']=[fill([g[0] for g in groups if g]+[
        2*(g[int(b.integers(1,len(g)))]//2)+int(b.integers(2))
        for g in groups if len(g)>1]) for _ in range(1000)]
    for m,rows in d.items():
        check(all(len(x)==16 and (m=='legacy' or len({i//2 for i in x})==16) for x in rows),m)
    return d

def gate(t,late):
    winner=min([k for k in ('random1','active1') if k in t],key=t.get)
    x=t[winner]
    rules=dict(reduction=t['legacy']>0 and x*100<=85*t['legacy'],
               uniform=x<t['uniform'],later=late[winner]<=late['legacy'],fair=x<=t['fair'])
    return winner,rules,all(rules.values())

def main():
    if Path('freeze.json').exists(): raise FileExistsError('use clean output directory')
    expected=read('digests.json')
    fs={}
    for u in U:
        p=R/u
        check(read(p/'done.json')['hashes']==expected[u],'manifest')
        for file in ('frozen.json','proposal.npz'):
            check(sha(p/file)==expected[u][file],file)
        fs[u]=read(p/'frozen.json')
        check(not fs[u]['fixture'] and len(set(fs[u]['P']+fs[u]['A']))==1280,u)
    note='all saved active rankings reproduced'
    try: rates=activity(fs)
    except (FileNotFoundError,ValueError,ImportError) as e:
        rates={}
        note='active1 unavailable: '+str(e)
    print(platform.python_version(),np.__version__,note,flush=True)
    submissions={u:submit(fs[u],j,rates.get(u)) for j,u in enumerate(U)}
    dump('draws.json',submissions)
    frozen=dict(draws=sha('draws.json'),source=sha('cpu.py'),protocol=sha('PROTOCOL.md'),
                inputs=sha('digests.json'),activity=note)
    dump('freeze.json',frozen)
    print('frozen',frozen,flush=True)
    check(sha('draws.json')==read('freeze.json')['draws'],'freeze')
    totals={}
    late={}
    loss={}
    with open('units.csv','w') as out:
        w=csv.writer(out)
        w.writerow(['unit','method','draws','best','mean_miss'])
        for j,(u,methods) in enumerate(read('draws.json').items()):
            p=R/u
            for file in ('oracle.json','A.npy'):
                check(sha(p/file)==expected[u][file],file)
            a=np.load(p/'A.npy',allow_pickle=False)
            check(a.shape==(len(fs[u]['edges']),1024) and np.isin(a,[-1,0,1]).all(),u)
            a=a.sum(1)
            check(a.tolist()==read(p/'oracle.json')['A'],u)
            if 'excluded' in methods:
                dump('hold.json',dict(excluded=u))
                return
            loss[u]={}
            for m,ids in methods.items():
                v=a.max()-a[ids].max(1)
                loss[u][m]=v.tolist()
                k=int(v.sum())*(1000//len(v))
                totals[m]=totals.get(m,0)+k
                late[m]=late.get(m,0)+(k if j>=3 else 0)
                w.writerow([u,m,len(v),a.max(),k/1000])
    dump('loss.json',loss)
    winner,rules,ok=gate(totals,late)
    verdict='PASS' if ok else 'STOP'
    lines=['# E170 CPU '+verdict,'',note,'','|方式|9単位平均|中後期合計|','|---|---:|---:|']
    for m in totals:
        lines.append(f'|{m}|{totals[m]/9000:.6f}|{late[m]/1000:.3f}|')
    lines+=['',winner+' '+str(rules),'','既知seed0の探索。1000回は独立親数に含めない。GPU未実行。']
    dump('gate.json',dict(winner=winner,verdict=verdict,rules=rules,total_milli=totals,later_milli=late))
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')
    print(*lines,sep='\n')

if __name__=='__main__': main()
