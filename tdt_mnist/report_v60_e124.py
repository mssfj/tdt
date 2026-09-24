"""Validate and summarize E124 without additional model/data evaluation."""
import hashlib,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e124-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(v):
    v=np.array(v);order=np.argsort(v,kind='stable');out=np.empty(len(v),float);i=0
    while i<len(v):
        j=i+1
        while j<len(v) and v[order[j]]==v[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2;i=j
    return out

def corr(x,y):
    a,b=rank(x),rank(y)
    if np.std(a)==0 or np.std(b)==0:return None
    return float(np.corrcoef(a,b)[0,1])
def avg(v):return float(np.mean(v)) if len(v) else None

def summarize(units):
    result=dict(units=len(units));roles=['proposal','selection','guard','reference']
    for role in roles:
        for kind in ['top_single','outside_single']:
            rows=[r for u in units for r in u['rows'] if r['kind']==kind];d=[r[role+'_delta'] for r in rows]
            result[f'{role}_{kind}']=dict(n=len(rows),improving=sum(v<0 for v in d),improving_rate=avg([v<0 for v in d]),near_zero=sum(abs(v)<=1e-7 for v in d),mean_delta=avg(d))
        for predictor in ['q','g']:
            vals=[];agreements=[]
            for u in units:
                singles=u['rows'][1:17];value=corr([v[predictor+'_prediction'] for v in singles],[v[role+'_delta'] for v in singles])
                if value is not None:vals.append(value)
                agreements.extend(np.sign(v[predictor+'_prediction'])==np.sign(v[role+'_delta']) for v in singles)
            result[f'{role}_{predictor}_spearman']=dict(mean=avg(vals),defined_units=len(vals))
            result[f'{role}_{predictor}_sign_agreement']=avg(agreements)
        for k in [2,4,8]:
            rows=[r for u in units for r in u['rows'] if r['kind']=='nested' and r['k']==k]
            values=[r[role+'_interaction'] for r in rows]
            result[f'{role}_interaction_k{k}']=dict(n=len(rows),mean=avg(values),positive_rate=avg([v>0 for v in values]),near_zero=sum(abs(v)<=1e-7 for v in values),sum_improves_but_set_does_not=sum(r[role+'_delta']-r[role+'_interaction']<0 and r[role+'_delta']>=0 for r in rows))
    selected=[u for u in units if u['rows'][u['chosen_candidate']]['changes']>0 and u['rows'][u['chosen_candidate']]['selection_delta']<0]
    accepted=[u for u in selected if u['virtual_accepted']]
    rejected=[u for u in selected if not u['virtual_accepted']]
    worse=[u for u in accepted if u['rows'][u['chosen_candidate']]['reference_delta']>0]
    result['selection']=dict(nonzero_improving=len(selected),guard_rejected=len(rejected),guard_rejection_rate=len(rejected)/len(selected) if selected else None,accepted=len(accepted),reference_worse_after_guard=len(worse),reference_worse_rate=len(worse)/len(accepted) if accepted else None,reference_near_zero_after_guard=sum(abs(u['rows'][u['chosen_candidate']]['reference_delta'])<=1e-7 for u in accepted),mean_reference_delta_after_guard=avg([u['rows'][u['chosen_candidate']]['reference_delta'] for u in accepted]))
    return result

def main():
    status=read(ROOT/'FINAL_STATUS.json');assert status['status']=='complete' and status['units']==96
    for n,h in read(ROOT/'source_hashes.json').items():assert sha(ROOT/'sources'/n)==h
    for p in read(ROOT/'parents.json'):assert sha(Path(p['path']))==p['sha256']
    summaries={};all_units=[]
    for name in ['e71','e122']:
        audit=read(ROOT/name/'audit.json');ca=read(ROOT/name/'candidate_audit.json')
        assert audit['passed'] and len(audit['scalar_finite_difference'])==16
        assert ca['passed'] and len(ca['records'])==16 and ca['weights_unchanged'] and ca['scales_unchanged']
        units=[]
        for seed in range(3):
            for layer in range(16):
                u=read(ROOT/name/f's{seed}-l{layer:02d}.json');rows=u['rows'];assert len(rows)==22
                assert u['data_order']==seed and u['layer']==layer and u['model']==name
                assert sum(u['top32_row_counts'])==32
                for row in rows:
                    assert row['changes']<=row['k']
                    for role in ['proposal','selection','guard','reference']:
                        assert math.isfinite(row[role+'_delta'])
                        assert abs(row[role+'_delta']-(row[role+'_ce']-rows[0][role+'_ce']))<1e-12
                        if row['kind']=='nested' and row['k']<=8:
                            expected=row[role+'_delta']-sum(r[role+'_delta'] for r in rows[1:row['changes']+1])
                            assert abs(expected-row[role+'_interaction'])<1e-12
                j=u['chosen_candidate'];assert j in [0,1,17,18,19,20,21]
                eligible=[0,1,17,18,19,20,21] if rows[1]['q_prediction']<0 else [0,17,18,19,20,21]
                assert j==min(eligible,key=lambda i:rows[i]['selection_ce'])
                assert u['virtual_accepted']==(rows[j]['changes']>0 and rows[j]['guard_delta']<0)
                units.append(u)
        summaries[name]=dict(all=summarize(units),by_data_order={str(seed):summarize([u for u in units if u['data_order']==seed]) for seed in range(3)})
        all_units+=units
    result=dict(status='complete',summaries=summaries,cost=status,limitations=['frozen-model reconstructed moments', 'same initialization seed', 'train reference is not population truth', 'parent and row exponent are confounded', 'no weight updates or validation/test evaluation'])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (ROOT/'INTEGRITY_AUDIT.json').write_text(json.dumps(dict(passed=True,units=96,candidate_measurements=96*22*4,source_hashes_verified=True,parent_hashes_verified=True,delta_and_interaction_recomputed=True,all_16_layer_audits=True,report_sha256=sha(Path(__file__))),indent=2)+'\n')
    for name,s in summaries.items():
        a=s['all'];print(name,json.dumps(dict(top_reference=a['reference_top_single'],outside_reference=a['reference_outside_single'],q_rank=a['reference_q_spearman'],g_rank=a['reference_g_spearman'],selection=a['selection'],interaction_k8=a['reference_interaction_k8']),indent=2))
if __name__=='__main__':main()
