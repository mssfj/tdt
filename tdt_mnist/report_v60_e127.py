"""Independently aggregate E127 saved per-example results and guard audit."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE/'results/e127-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def classify(d):return 'improving' if d < -1e-7 else 'worsening' if d > 1e-7 else 'near_zero'
def stats(ls,pr,y):return dict(loss=float(ls.astype(np.float64).mean()),accuracy=float(np.mean(pr==y)),errors=int(np.count_nonzero(pr!=y)),n=len(y))
def save(n,d):(ROOT/n).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main():
    status=read(ROOT/'FINAL_STATUS.json');assert status['status']=='complete' and status['guard_candidates']==74
    runtime=read(ROOT/'RUNTIME_AUDIT.json');assert runtime['passed'] and runtime['source_weights_unchanged']
    for name,h in read(ROOT/'source_hashes.json').items():assert sha(ROOT/'sources'/name)==h
    for v in read(ROOT/'input_hashes.json').values():assert sha(Path(v['path']))==v['sha256'] and sha(ROOT/'inputs'/v['copy'])==v['sha256']
    labels=np.load(ROOT/'train_labels.npy');assert len(labels)==50000
    index=read(ROOT/'evaluation_index.json');values={};max_float32_aggregation_error=0.
    for k,r in index.items():
        with np.load(ROOT/'evaluations'/f'{k}.npz') as z:
            assert hashlib.sha256(z['codes'].tobytes()+z['scales'].tobytes()).hexdigest()==k
            assert np.isfinite(z['losses']).all() and np.isfinite(z['alternate_losses']).all()
            a=stats(z['losses'],z['predictions'],labels);b=stats(z['alternate_losses'],z['alternate_predictions'],labels)
            assert a==r['canonical'] and b==r['alternate']
            assert int(np.count_nonzero(z['predictions']!=z['alternate_predictions']))==r['shape_prediction_disagreements']
            chunk32=sum(float(np.sum(z['losses'][i:i+256],dtype=np.float32)) for i in range(0,50000,256))/50000
            err=abs(chunk32-a['loss']);assert err<1e-6;max_float32_aggregation_error=max(max_float32_aggregation_error,err)
            values[k]=(a,b,z['predictions'].copy())
    endpoints=read(ROOT/'endpoints.json');e={r['model']:r for r in endpoints};assert len(e)==8
    for r in endpoints:
        assert values[r['state_key']][0]==r['train'] and values[r['state_key']][1]==r['train_alternate']
        with np.load(ROOT/'evaluations'/f"{r['model']}_validation.npz") as z:assert stats(z['losses'],z['predictions'],z['labels'])==r['validation']
    comparisons=[]
    for before,after in [('e71_best','e71_last'),('e122_best','e122_last')]+[('e71_best',f'e126_{m}_last') for m in ['rms','exact_same','exact_independent']]:
        a,b=e[before],e[after]
        comparisons.append(dict(before=before,after=after,train_ce_delta=b['train']['loss']-a['train']['loss'],alternate_train_ce_delta=b['train_alternate']['loss']-a['train_alternate']['loss'],validation_ce_delta=b['validation']['loss']-a['validation']['loss'],train_error_delta=b['train']['errors']-a['train']['errors'],validation_error_delta=b['validation']['errors']-a['validation']['errors']))
    rows=read(ROOT/'guard_decisions.json');assert len(rows)==74
    for r in rows:
        a,b=values[r['before_key']],values[r['candidate_key']]
        assert r['train_delta']==b[0]['loss']-a[0]['loss'];assert r['alternate_train_delta']==b[1]['loss']-a[1]['loss']
        assert classify(r['train_delta'])==r['classification'] and classify(r['alternate_train_delta'])==r['alternate_classification']
        assert r['shape_sensitive']==(r['classification']!=r['alternate_classification'])
        assert r['corrected']==int(np.count_nonzero((a[2]!=labels)&(b[2]==labels)))
        assert r['broken']==int(np.count_nonzero((a[2]==labels)&(b[2]!=labels)))
        assert r['accepted']==(r['guard_delta']<0)
    counts={}
    for mode in ['exact_same','exact_independent']:
        group=[r for r in rows if r['mode']==mode];modecounts={}
        for accepted in [True,False]:
            part=[r for r in group if r['accepted']==accepted];stable=[r for r in part if not r['shape_sensitive']]
            modecounts['accepted' if accepted else 'rejected']=dict(total=len(part),shape_sensitive=len(part)-len(stable),canonical_counts={c:sum(r['classification']==c for r in part) for c in ['improving','worsening','near_zero']},robust_counts={c:sum(r['classification']==c for r in stable) for c in ['improving','worsening','near_zero']},robust_denominator=len(stable),sum_train_delta=float(sum(r['train_delta'] for r in part)),sum_alternate_train_delta=float(sum(r['alternate_train_delta'] for r in part)))
        endpoint=next(v for v in comparisons if v['after']==f'e126_{mode}_last')
        assert abs(modecounts['accepted']['sum_train_delta']-endpoint['train_ce_delta'])<1e-10
        assert abs(modecounts['accepted']['sum_alternate_train_delta']-endpoint['alternate_train_ce_delta'])<1e-10
        counts[mode]=modecounts
    result=dict(status='complete',endpoints=endpoints,endpoint_comparisons=comparisons,guard_counts=counts,numerical=dict(shape_sensitive_candidates=sum(r['shape_sensitive'] for r in rows),max_float32_chunk_aggregation_difference=max_float32_aggregation_error),cost=status,limitations=['single initialization seed', 'empirical train objective includes selection and guard samples', 'only 74 selected nonzero candidates, not all possible candidates', 'rms trajectory not reconstructable from saved coordinates', 'validation used only for fixed endpoint reporting, no model selection', 'no new optimization or test evaluation'])
    save('summary.json',result);save('INTEGRITY_AUDIT.json',dict(passed=True,all_example_arrays_recomputed=True,all_input_and_source_hashes_verified=True,guard_classifications_recomputed=True,endpoint_differences_and_both_shape_telescoping_verified=True,per_model_state_keys_verified=True,report_sha256=sha(Path(__file__))))
    with (ROOT/'guard_decisions.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(endpoint_comparisons=comparisons,guard_counts=counts,numerical=result['numerical']),indent=2))
if __name__=='__main__':main()
