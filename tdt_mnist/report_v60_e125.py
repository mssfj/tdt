"""Independent paired history-length analysis; no model evaluation."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
from report_v60_e124 import summarize
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e125-v60-20260924'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,d):(ROOT/name).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def extended(units):
    a=summarize(units)
    a['virtual_reference_delta_per_unit']=float(np.mean([u['rows'][u['chosen_candidate']]['reference_delta'] if u['virtual_accepted'] else 0. for u in units]))
    return a

def main():
    status=read(ROOT/'FINAL_STATUS.json');assert status['status']=='complete' and status['units']==288
    for name,h in read(ROOT/'source_hashes.json').items():assert sha(ROOT/'sources'/name)==h
    for p in read(ROOT/'parents.json'):assert sha(Path(p['path']))==p['sha256']
    summaries={};pairs=[];decisions={};table=[];rounding_count=0;max_rounding_error=0.
    for name in ['e71','e122']:
        audit=read(ROOT/name/'audit.json');ca=read(ROOT/name/'candidate_audit.json')
        assert audit['passed'] and len(audit['scalar_finite_difference'])==16
        assert ca['passed'] and len(ca['records'])==48 and ca['weights_unchanged'] and ca['scales_unchanged']
        assert ca['moment_numpy_oracle_passed'] and ca['paired_gradient_and_baseline_passed']
        by_visits={t:[] for t in [1,8,32]}
        for seed in range(3):
            for layer in range(16):
                paired={}
                for t in [1,8,32]:
                    u=read(ROOT/name/f's{seed}-l{layer:02d}-t{t}.json');rows=u['rows']
                    assert u['data_order']==seed and u['layer']==layer and u['model']==name and u['moment_visits']==t
                    assert u['moment_numpy_oracle_passed'] and u['paired_gradient_and_baseline_passed']
                    assert len(rows)==22 and sum(u['top32_row_counts'])==32
                    for row in rows:
                        assert row['visits']==t and row['changes']<=row['k']
                        for role in ['proposal','selection','guard','reference']:
                            assert math.isfinite(row[role+'_delta'])
                            exact_delta=row[role+'_ce']-rows[0][role+'_ce']
                            stored_delta=row[role+'_delta']
                            assert stored_delta==float(np.float32(row[role+'_ce'])-np.float32(rows[0][role+'_ce']))
                            error=abs(stored_delta-exact_delta)
                            assert error<=.5*abs(float(np.spacing(np.float32(exact_delta))))
                            assert np.sign(stored_delta)==np.sign(exact_delta)
                            rounding_count+=int(error>0);max_rounding_error=max(max_rounding_error,error)
                            if row['kind']=='nested' and row['k']<=8:
                                expected=row[role+'_delta']-sum(r[role+'_delta'] for r in rows[1:row['changes']+1])
                                assert abs(expected-row[role+'_interaction'])<1e-12
                    eligible=[0,1,17,18,19,20,21] if rows[1]['q_prediction']<0 else [0,17,18,19,20,21]
                    j=u['chosen_candidate'];assert j==min(eligible,key=lambda i:rows[i]['selection_ce'])
                    assert u['virtual_accepted']==(rows[j]['changes']>0 and rows[j]['guard_delta']<0)
                    paired[t]=u;by_visits[t].append(u);table.extend(rows)
                for t in [1,32]:
                    assert paired[t]['batch_sha256']==paired[8]['batch_sha256']
                    for role in ['proposal','selection','guard','reference']:assert paired[t]['rows'][0][role+'_ce']==paired[8]['rows'][0][role+'_ce']
                values={t:float(np.mean([v['reference_delta'] for v in u['rows'][1:9]])) for t,u in paired.items()}
                pairs.append(dict(model=name,data_order=seed,layer=layer,top_mean_reference_delta={str(t):v for t,v in values.items()},difference_t32_minus_t8=values[32]-values[8],difference_t1_minus_t8=values[1]-values[8]))
        summaries[name]={str(t):dict(all=extended(units),by_data_order={str(seed):extended([u for u in units if u['data_order']==seed]) for seed in range(3)}) for t,units in by_visits.items()}
        a,b=summaries[name]['8']['all'],summaries[name]['32']['all']
        deltas=[float(np.mean([p['difference_t32_minus_t8'] for p in pairs if p['model']==name and p['data_order']==seed])) for seed in range(3)]
        criteria=dict(all_three_data_orders_lower_top_mean=all(d<0 for d in deltas),top_improvement_rate_gain_at_least_5pp=b['reference_top_single']['improving_rate']-a['reference_top_single']['improving_rate']>=.05-1e-12,lower_virtual_reference_delta_per_unit=b['virtual_reference_delta_per_unit']<a['virtual_reference_delta_per_unit'])
        decisions[name]=dict(paired_top_mean_differences_by_data_order=deltas,criteria=criteria,passed=all(criteria.values()))
    passed=all(d['passed'] for d in decisions.values())
    save('summary.json',dict(status='complete',summaries=summaries,cost=status,paired_units=pairs))
    save('FINAL_DECISION.json',dict(status='history_followup_supported' if passed else 'history_followup_criterion_not_met',decisions=decisions,adopted=False,training_accuracy_improvement_verified=False,test_evaluations=0))
    save('INTEGRITY_AUDIT.json',dict(passed=True,paired_units=96,conditions=288,candidate_batch_evaluations=25344,frozen_sources_verified=True,parents_verified=True,paired_batch_hashes_and_baseline_ce_verified=True,selection_and_interactions_recomputed=True,fp32_difference_rounding_records=rounding_count,max_fp64_reconstruction_difference=max_rounding_error,all_saved_differences_match_fp32_arithmetic_exactly=True,all_difference_signs_match_fp64=True,report_sha256=sha(Path(__file__))))
    fields=sorted(set().union(*(r.keys() for r in table)))
    with (ROOT/'candidates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)
    print(json.dumps(read(ROOT/'FINAL_DECISION.json'),indent=2))
    for name,conditions in summaries.items():
        for t,v in conditions.items():
            a=v['all'];print(name,t,json.dumps(dict(top=a['reference_top_single'],proposal_correlation=a['proposal_q_spearman'],reference_correlation=a['reference_q_spearman'],virtual_delta=a['virtual_reference_delta_per_unit'],selection=a['selection'])))
if __name__=='__main__':main()
