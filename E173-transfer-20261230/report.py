"""Read-only replay of E173 decisions and loss decomposition. No model imports."""
from pathlib import Path
import json,io,gzip,csv,hashlib
import numpy as np

def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unpack(p): return np.load(io.BytesIO(gzip.decompress(Path(p).read_bytes())),allow_pickle=False)
def check(b): 
    if not b: raise ValueError('HOLD: integrity failure')
def report():
    meta=read('freeze.json')
    for p,h in meta['hashes'].items(): check(sha(p)==h)
    names=meta['arms']
    sub=unpack('submitted.gz')
    ids=sub['ids']
    check(ids.shape==(18,1005,16) and len(np.unique(np.concatenate((sub['P'].flatten(),sub['A'].flatten()))))==19968)
    rows=read('units.json')
    results=[]
    audit_sha={}
    totals=[]
    times=[]
    for j,row in enumerate(rows):
        p=Path(f'a{j:02}.gz')
        if not p.exists(): continue
        audit_sha[str(p)]=sha(p)
        data=unpack(p)
        d=data['d']
        ce=data['ce']
        sec=float(data['seconds'])
        n=len(row['edges'])
        check(d.shape==(n,1024) and np.isin(d,[-1,0,1]).all() and ce.shape==(n,) and np.isfinite(ce).all())
        gains=d.sum(1)
        mix=row['mix']
        check(np.isin(np.delete(ids[j],4,axis=0),mix).all() and (np.diff(np.sort(ids[j]//2,axis=1),axis=1)>0).all())
        check((ids[j,0]//2==ids[j,1]//2).all())
        s,t,l=row['unit']
        times.append([row['prep'],row['sensitivity'],row['total'],sec])
        unit=[]
        for k,name in enumerate(names):
            choice=ids[j,k:k+1] if k<5 else ids[j,5:]
            best=gains[choice].max(1)
            bound=gains.max() if name=='FairS' else gains[mix].max()
            gen=int(gains.max()-bound)
            sel=int((bound-best).sum())*(1000//len(choice))
            miss=gen*1000+sel
            unit.append(miss)
            extra=row['extra'][name] if k<5 else row['extra']['Uniform1000']/1000
            results.append([j,s,t,l,n,name,int(gains.max()),gen,sel/1000,miss/1000,float(ce[choice].mean()),
                            extra,row['prep'],row['sensitivity'],row['total'],sec])
        totals.append(unit)
    with open('units.csv','w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow('j seed stage layer n method best generation selection miss mean_ce_gain extra_seconds prep_seconds sensitivity_seconds proposal_all_seconds audit_seconds'.split())
        w.writerows(results)
    Path('audit_sha.json').write_text(json.dumps(audit_sha,indent=2)+'\n')
    if len(totals)!=18:
        print('HOLD',len(totals))
        return
    x=np.array(totals).reshape(2,3,3,6)
    seed=x.sum((1,2))
    all_=seed.sum(0)
    later=x[:,1:].sum((0,1,2))
    rules=dict(uniform=bool(all_[0]<all_[5]),fair=bool(all_[4]>0 and all_[0]*100<=85*all_[4]),
               later=bool(later[0]<=later[5]),per_seed=bool((seed[:,0]<=seed[:,5]).all()))
    verdict='PASS' if all(rules.values()) else 'STOP'
    lines=['# E173 CPU '+verdict,'','18/18単位。A正解数取り逃し合計。小さいほど良い。','',
           '|方式|全体|seed1|seed2|初期|中期|後期|中後期|層1|層7|層13|生成|選抜|平均CE減少|',
           '|---|'+'---:|'*13]
    for k,name in enumerate(names):
        z=x[:,:,:,k]
        a=np.array([all_[k],*seed[:,k],*z.sum((0,2)),later[k],*z.sum((0,1))])/1000
        b=np.array([r[7:11] for r in results if r[5]==name])
        lines.append('|'+name+'|'+'|'.join(f'{v:.3f}' for v in [*a,b[:,0].sum(),b[:,1].sum()])+f'|{b[:,3].mean():.8f}|')
    tm=np.array(times).sum(0)
    lines+=['',str(rules),'',f'準備 {tm[0]:.3f}s、感度 {tm[1]:.3f}s（ともに全提案 {tm[2]:.3f}s の内数）。全件監査 {tm[3]:.3f}s。起動等込み計上 {sum(read("budget.json").values()):.3f}s。','',
            '既知2系列の別標本診断。学習や独立した未知親への一般化は未検証。']
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')
    print(*lines,sep='\n')

if __name__=='__main__': report()
