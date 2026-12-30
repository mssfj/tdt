"""Offline CPU replay and paired summary."""
from pathlib import Path
import json,hashlib,csv,gzip,io
import numpy as np
def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unpack(p): return np.load(io.BytesIO(gzip.decompress(Path(p).read_bytes())),allow_pickle=False)
def check(ok):
    if not ok: raise ValueError('HOLD')
def gate(x):
    totals=x.sum(0)
    if totals[3]==0 or not x.any(): return 'HOLD',{}
    checks=dict(uniform=bool(totals[0]<totals[5]),shuffle=bool(totals[0]<totals[4]),
                fair15=bool(100*totals[0]<=85*totals[3]),
                seeds=bool((x[:,0]<=x[:,5]).all()))
    return ('initial PASS' if all(checks.values()) else 'STOP'),checks

def report():
    f=read('freeze.json')
    for p,h in f['hashes'].items(): check(sha(p)==h)
    names=f['arms']
    ids=unpack('choices.gz')['ids']
    pred=unpack('pred.gz')
    rows=read('rows.json')
    check(len(rows)==12 and ids.shape==(12,2004,16))
    if any(not Path(f'a{j:02}.gz').exists() for j in range(12)):
        print('HOLD incomplete')
        return
    y=[]; raw=[]; hashes={}; times=[]
    with open('units.csv','w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['seed','layer',*names,*['Cross_minus_'+m for m in names[1:]],
                    'different_ID','different_edge','primary_tie','ID_tie','sign_ID','zero_net','zero_example','audit_s'])
        for j,r in enumerate(rows):
            file=f'a{j:02}.gz'
            hashes[file]=sha(file)
            a=unpack(file)
            d=a['d']
            check(d.shape==(256,1024) and np.isin(d,[-1,0,1]).all() and np.isfinite(a['ce']).all())
            gains=d.sum(1)
            miss=gains.max()-gains[ids[j]].max(1)
            raw.append(miss)
            vals=np.r_[1000*miss[:4],miss[4:1004].sum(),miss[1004:].sum()]
            y.append(vals)
            d0=pred['d'][j]
            c=d0.sum(1);g=pred['gain'][j]
            for k,(primary,secondary) in enumerate([(c,g),(c*0,g),(c,g*0),(c*0,-np.array(r['costs']))]):
                ranks=sorted(range(256),key=lambda i:(-primary[i],-secondary[i],i))
                chosen={}
                for i in ranks: chosen.setdefault(i//2,i)
                seq=list(chosen.values())
                check(seq[:16]==ids[j,k].tolist())
                if k==0:
                    u,v=seq[15:17]
                    check(r['ties']['ID']==bool(c[u]==c[v] and g[u]==g[v]))
            cross,margin=ids[j,:2]
            z=r['ties']
            times.append(float(a['seconds']))
            w.writerow([r['seed'],r['layer'],*(vals/1000),*((vals[0]-vals[1:])/1000),
                 len(set(cross)-set(margin)),len(set(cross//2)-set(margin//2)),int(z['primary']),int(z['ID']),
                 z['sign_ID'],int((c==0).sum()),int((d0==0).sum()),times[-1]])
    np.save('loss.npy',np.stack(raw))
    x=np.array(y).reshape(4,3,6)
    verdict,criteria=gate(x.sum(1))
    lines=['# E175 '+verdict,'','初期限定12/12。中後期はNA。A正解数取り逃し合計、低いほど良い。','',
           '|方式|合計|175005|175006|175007|175008|層1|層7|層13|','|---|'+'---:|'*8]
    for k,m in enumerate(names):
        v=x[:,:,k]/1000
        lines.append('|'+m+'|'+'|'.join(f'{z:.3f}' for z in [v.sum(),*v.sum(1),*v.sum(0)])+'|')
    stats=dict(primary_tie=sum(r['ties']['primary'] for r in rows),ID_tie=sum(r['ties']['ID'] for r in rows),
               sign_tie=sum(r['ties']['sign_ID'] for r in rows),
               zero_d=float((pred['d']==0).mean()),zero_net=float((pred['d'].sum(2)==0).mean()),
               shared_ID=sum(len(set(a)&set(b)) for a,b in ids[:,:2]),
               shared_edge=sum(len(set(a//2)&set(b//2)) for a,b in ids[:,:2]),
               audit_s=sum(times),total_s=sum(read('budget.json').values()))
    for k in ('prep','main','suffix','fair_seconds','shuffle1000','uniform1000'):
        stats[k]=sum(r['stats'][k] for r in rows)
    for k in ('direct256','direct64','actual_changes','pred_changes','hits','mismatch','inject_mismatch','shape_mismatch'):
        stats[k]=sum(r['diag'][k] for r in rows)
    lines+=['',str(criteria),'','各単位の対比較と16位での同点はunits.csv、計時・照合はgate.json参照。']
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')
    Path('gate.json').write_text(json.dumps(dict(verdict=verdict,criteria=criteria,stats=stats,hashes=hashes),indent=2))
    print(*lines,sep='\n')
    print(stats)
if __name__=='__main__': report()
