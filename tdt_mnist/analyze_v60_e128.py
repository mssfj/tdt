"""Frozen E127 per-example CE/correctness diagnostic; no model evaluation."""
import csv, hashlib, json, shutil, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e128-v60-20260924'
OLD=HERE/'results/e127-v60-20260924'
def read(p): return json.loads(p.read_text())
def write(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def category(d): return 'improving' if d < -1e-7 else 'worsening' if d > 1e-7 else 'near_zero'
def direction(d): return 'fewer' if d<0 else 'more' if d>0 else 'equal'
def decompose(a,b,y,prefix=''):
    x=a[prefix+'losses'].astype(np.float64); z=b[prefix+'losses'].astype(np.float64)
    p=a[prefix+'predictions']; q=b[prefix+'predictions']; c=p==y; e=q==y; d=z-x; n=len(y)
    masks={'CC':c&e,'WC':~c&e,'CW':c&~e,'WW':~c&~e}
    groups={}
    for k,m in masks.items():
        groups[k]={'n':int(m.sum()),'contribution':float(d[m].sum()/n),'mean_delta':float(d[m].mean()) if m.any() else None,'ce_before_contribution':float(x[m].sum()/n),'ce_after_contribution':float(z[m].sum()/n),'improvement_mass':float(-np.minimum(d[m],0).sum()/n),'worsening_mass':float(np.maximum(d[m],0).sum()/n),'ce_decreased':int((d[m]<0).sum()),'ce_increased':int((d[m]>0).sum()),'ce_equal':int((d[m]==0).sum()),'prediction_changed':int((p[m]!=q[m]).sum())}
    benefit=-np.minimum(d,0); total=benefit.sum(); ordered=np.sort(benefit)[::-1]
    high=np.argsort(-x,kind='stable')[:max(1,n//100)]
    return {'n':n,'ce_delta':float(d.mean()),'error_delta':int((~e).sum()-(~c).sum()),'classification':category(d.mean()),'error_direction':direction(int(c.sum()-e.sum())),'groups':groups,'improvement_mass':float(total/n),'worsening_mass':float(np.maximum(d,0).sum()/n),'top_benefit_share':{str(f):float(ordered[:max(1,int(n*f))].sum()/total) if total else None for f in [.001,.01]},'before_highest_ce_1pct':{'n':len(high),'contribution':float(d[high].sum()/n),'groups':{k:{'n':int(m[high].sum()),'contribution':float(d[high][m[high]].sum()/n)} for k,m in masks.items()}}}
def main():
    start=time.perf_counter(); ROOT.mkdir(exist_ok=False); inp=ROOT/'inputs'; inp.mkdir(); (inp/'evaluations').mkdir(); src=ROOT/'sources'; src.mkdir()
    for name in ['E128_CE_TRANSITIONS_PROTOCOL.md','analyze_v60_e128.py']: shutil.copy2(HERE/name,src/name)
    manifest=read(OLD/'archive_manifest.json'); hashes={}
    files=[OLD/'endpoints.json',OLD/'guard_decisions.json',OLD/'train_labels.npy']+sorted((OLD/'evaluations').glob('*.npz'))
    for p in files:
        h=sha(p); assert manifest[str(p.relative_to(HERE.parent))]==h
        rel=p.relative_to(OLD); shutil.copy2(p,inp/rel); hashes[str(rel)]=h
    write(ROOT/'input_hashes.json',hashes)
    ends={r['model']:r for r in read(inp/'endpoints.json')}; decisions=read(inp/'guard_decisions.json'); y=np.load(inp/'train_labels.npy'); cache={}
    def state(key):
        if key not in cache:
            with np.load(inp/'evaluations'/f'{key}.npz') as f: cache[key]={k:f[k] for k in f.files}
        return cache[key]
    pairs=[('e71_best','e71_last'),('e122_best','e122_last')]+[('e71_best',f'e126_{m}_last') for m in ['rms','exact_same','exact_independent']]
    endpoints=[]
    for before,after in pairs:
        a=state(ends[before]['state_key']); b=state(ends[after]['state_key'])
        for split in ['train','validation']:
            if split=='validation':
                a=state(before+'_validation'); b=state(after+'_validation'); labels=a['labels']; assert np.array_equal(labels,b['labels'])
            else: labels=y
            r={'before':before,'after':after,'split':split,'canonical':decompose(a,b,labels)}
            if split=='train': r['alternate']=decompose(a,b,labels,'alternate_')
            endpoints.append(r)
    candidates=[]
    for r in decisions:
        a=state(r['before_key']); b=state(r['candidate_key'])
        candidates.append({'mode':r['mode'],'step':r['step'],'accepted':r['accepted'],'before_key':r['before_key'],'candidate_key':r['candidate_key'],'canonical':decompose(a,b,y),'alternate':decompose(a,b,y,'alternate_')})
    counts={}
    for mode in ['exact_same','exact_independent']:
        counts[mode]={}
        for accepted in [True,False]:
            selected=[r for r in candidates if r['mode']==mode and r['accepted']==accepted]
            table={}
            for shape in ['canonical','alternate']:
                table[shape]={ce:{err:sum(r[shape]['classification']==ce and r[shape]['error_direction']==err for r in selected) for err in ['fewer','equal','more']} for ce in ['improving','near_zero','worsening']}
            table.update(n=len(selected),ce_shape_sensitive=sum(r['canonical']['classification']!=r['alternate']['classification'] for r in selected),error_sign_shape_sensitive=sum(r['canonical']['error_direction']!=r['alternate']['error_direction'] for r in selected))
            counts[mode]['accepted' if accepted else 'rejected']=table
    write(ROOT/'endpoint_decomposition.json',endpoints); write(ROOT/'candidate_decomposition.json',candidates)
    write(ROOT/'summary.json',{'status':'computed','counts':counts,'seconds':time.perf_counter()-start,'new_training':0,'new_model_evaluations':0,'test_evaluations':0})
    rows=[]
    for kind,data in [('endpoint',endpoints),('candidate',candidates)]:
        for r in data:
            identity={k:v for k,v in r.items() if k not in ['canonical','alternate','before_key','candidate_key']}
            for shape in ['canonical','alternate']:
                if shape not in r: continue
                for group,g in r[shape]['groups'].items():rows.append(dict(kind=kind,**identity,shape=shape,group=group,**g))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/'decomposition.csv').open('w') as f:
        w=csv.DictWriter(f,fields); w.writeheader(); w.writerows(rows)
    print(json.dumps(counts,indent=2)); print('elapsed',time.perf_counter()-start)
if __name__=='__main__':main()
