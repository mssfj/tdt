"""Fixed-checkpoint late candidate diagnostics: train only, no updates."""
import ast,csv,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,SHAPES,setup,datasets,matrices,dump
from forward_coordinate_engine_v2 import model_forward
from row_score_moment_engine import RowScoreMomentEngine
from activation_evaluator import ActivationEvaluator
from audit_v60_e122 import audit
from experiment_v60 import sync

ROOT=HERE/'results/e125-v60-20260924'
B=8192
PARENTS=[('e71',0,HERE/'results/e71-v60-20260920/trajectories/s0/best.pt'),('e122',1,HERE/'results/e122-v60-20260921/trajectories/s0/best.pt')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    ROOT.mkdir(parents=True,exist_ok=False);src=ROOT/'sources';src.mkdir()
    todo=[Path(__file__).stem];seen=set()
    while todo:
        name=todo.pop()
        if name in seen:continue
        seen.add(name);p=HERE/(name+'.py');body=p.read_text();(src/p.name).write_text(body)
        for n in ast.walk(ast.parse(body)):
            names=[n.module] if isinstance(n,ast.ImportFrom) else [v.name for v in n.names] if isinstance(n,ast.Import) else []
            for v in names:
                if v and (HERE/(v.split('.')[0]+'.py')).exists():todo.append(v.split('.')[0])
    for name in ['E125_HISTORY_DIAGNOSTIC_PROTOCOL.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:(src/name).write_bytes((HERE/name).read_bytes())
    dump(ROOT/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
    dump(ROOT/'parents.json',[dict(name=n,power=p,path=str(f),sha256=sha(f)) for n,p,f in PARENTS])

@torch.no_grad()
def main():
    freeze();setup(0);started=time.perf_counter();data=datasets();x,y=data[0]
    dump(ROOT/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),data_seconds=time.perf_counter()-started))
    total_start=time.perf_counter();unit_count=0;timings=[]
    for mi,(name,power,path) in enumerate(PARENTS):
        ck=torch.load(path,map_location='cpu',weights_only=False);c=ck['codes'].cuda();s=ck['scales'].cuda();original=c.clone();original_s=s.clone()
        out=ROOT/name;out.mkdir();start=time.perf_counter();pool=torch.cuda.graph_pool_handle()
        engines=[RowScoreMomentEngine(l,batch=B,radius=.01,pool=pool,activation='relu',power=power) for l in range(16)]
        select=ActivationEvaluator(7,B,activation='relu');guard=ActivationEvaluator(2,B,activation='relu');ev=ActivationEvaluator(22,B,activation='relu');sync();prep=time.perf_counter()-start
        start=time.perf_counter();audit(engines,select,guard,c,s,x,y,B,False,out);audittime=time.perf_counter()-start
        del select,guard
        start=time.perf_counter();candidate_audits=[]
        for seed in range(3):
            for l,e in enumerate(engines):
                if time.perf_counter()-total_start>1800:
                    dump(ROOT/'FINAL_STATUS.json',dict(status='incomplete_time_limit',units=unit_count));return
                rng=np.random.default_rng(1250000+1000*mi+100*seed+l)
                ids=rng.choice(len(x),4*B,replace=False);parts=dict(zip(['proposal','selection','guard','reference'],ids.reshape(4,B)))
                assert len(np.unique(ids))==4*B
                history_pool=np.setdiff1d(np.arange(len(x)),ids[B:]);e.reset_statistics()
                snapshots={1:(e.first.clone(),e.second.clone(),0)}
                oracle_m=np.zeros(e.first.numel(),dtype=np.float64);oracle_v=oracle_m.copy()
                oracle_states={1:(oracle_m.copy(),oracle_v.copy())}
                for visit in range(31):
                    ix=rng.choice(history_pool,B,replace=False)
                    e.propose(c,s,x[ix],y[ix],rng)
                    grad=e.gradient.cpu().numpy().astype(np.float64)
                    oracle_m=.9*oracle_m+.1*grad;oracle_v=.99*oracle_v+.01*grad**2
                    if visit+2 in [8,32]:
                        snapshots[visit+2]=(e.first.clone(),e.second.clone(),e.t)
                        oracle_states[visit+2]=(oracle_m.copy(),oracle_v.copy())
                permutation=np.random.default_rng(1259000+1000*mi+100*seed+l).permutation(e.first.numel())
                baseline_losses=None;reference_gradient=None
                for visits in [1,8,32]:
                    prev_m,prev_v,prev_t=snapshots[visits]
                    e.first.copy_(prev_m);e.second.copy_(prev_v);e.t=prev_t
                    nested=e.propose(c,s,x[parts['proposal']],y[parts['proposal']],rng).clone()
                    assert e.t==visits
                    current_g=e.gradient.cpu().numpy().astype(np.float64)
                    expected_m=.9*oracle_states[visits][0]+.1*current_g
                    expected_v=.99*oracle_states[visits][1]+.01*current_g**2
                    np.testing.assert_allclose(e.first.cpu().numpy(),expected_m,rtol=2e-5,atol=1e-9)
                    np.testing.assert_allclose(e.second.cpu().numpy(),expected_v,rtol=2e-5,atol=1e-12)
                    if reference_gradient is None:reference_gradient=e.gradient.clone()
                    else:assert torch.equal(reference_gradient,e.gradient)
                    q=e.adjusted_score.clone();g=e.gradient.clone();base=c[OFF[l]:OFF[l+1]]
                    costs=torch.stack([torch.where(base>-1,-q,torch.inf),torch.where(base<1,q,torch.inf)],1)
                    values,edge=costs.min(1);ranking=torch.argsort(values,stable=True);top=ranking[:8].cpu().numpy();outside=ranking[32:].cpu().numpy();random_ix=permutation[~np.isin(permutation,ranking[:32].cpu().numpy())][:8]
                    targets=[base.clone()];meta=[dict(kind='zero',k=0)]
                    for kind,indices in [('top_single',top),('outside_single',random_ix)]:
                        for i in indices:
                            i=int(i);delta=int(2*edge[i]-1);z=base.clone();z[i]+=delta;targets.append(z);meta.append(dict(kind=kind,k=1,coordinate=i,direction=delta))
                    for k,target in zip([2,4,8,16,32],nested[2:]):targets.append(target);meta.append(dict(kind='nested',k=k))
                    targets=torch.stack(targets);assert len(targets)==22
                    assert bool((targets.abs()<=1).all()) and bool(((targets-base).abs()<=1).all())
                    changes=(targets-base).float();assert bool(((changes!=0).sum(1)<=torch.tensor([m['k'] for m in meta],device='cuda')).all())
                    measured={}
                    for role,ix in parts.items():
                        measured[role]=ev.losses(c,s,np.arange(OFF[l],OFF[l+1]),targets.cpu().numpy(),x,y,np.tile(ix,(22,1))).copy()
                    current_baseline={role:float(losses[0]) for role,losses in measured.items()}
                    if baseline_losses is None:baseline_losses=current_baseline
                    else:assert current_baseline==baseline_losses
                    max_error=0.
                    if seed==0:
                        for j,target in enumerate(targets):
                            changed=c.clone();changed[OFF[l]:OFF[l+1]]=target
                            eager=float(F.cross_entropy(model_forward(x[parts['proposal']],matrices(changed,s),'relu'),y[parts['proposal']]))
                            max_error=max(max_error,abs(eager-measured['proposal'][j]))
                        assert max_error<1e-6
                        candidate_audits.append(dict(layer=l,visits=visits,max_error=max_error))
                    rows=[]
                    for j,m in enumerate(meta):
                        row=dict(model=name,data_order=seed,layer=l,visits=visits,candidate=j,**m,changes=int((changes[j]!=0).sum()),q_prediction=float(changes[j]@q),g_prediction=float(changes[j]@g))
                        for role,losses in measured.items():row[role+'_ce']=float(losses[j]);row[role+'_delta']=float(losses[j]-losses[0])
                        if m['kind']=='nested' and m['k']<=8:
                            n=int((changes[j]!=0).sum())
                            for role,losses in measured.items():row[role+'_interaction']=float((losses[j]-losses[0])-sum(losses[i+1]-losses[0] for i in range(n)))
                        rows.append(row)
                    legal_nested=[0,1,17,18,19,20,21]
                    # k1 is zero if no coordinate has negative cost.
                    if float(values[ranking[0]])>=0:legal_nested=[0,17,18,19,20,21]
                    chosen=min(legal_nested,key=lambda j:measured['selection'][j]);accepted=bool(measured['guard'][chosen]<measured['guard'][0]) and rows[chosen]['changes']>0
                    row_counts=np.bincount((ranking[:32].cpu().numpy()//SHAPES[l][1]),minlength=SHAPES[l][0]).tolist()
                    record=dict(model=name,data_order=seed,layer=l,power=power,moment_visits=visits,moment_numpy_oracle_passed=True,paired_gradient_and_baseline_passed=True,batch_sha256={role:hashlib.sha256(ix.tobytes()).hexdigest() for role,ix in parts.items()},rows=rows,chosen_candidate=chosen,virtual_accepted=accepted,top32_row_counts=row_counts)
                    dump(out/f's{seed}-l{l:02d}-t{visits}.json',record);unit_count+=1
                    assert torch.equal(c,original) and torch.equal(s,original_s)
                    if l%4==3 and visits==32:print(name,'order',seed,'layer',l,'conditions',unit_count,flush=True)
        sync();seconds=time.perf_counter()-start
        dump(out/'candidate_audit.json',dict(passed=True,records=candidate_audits,weights_unchanged=True,scales_unchanged=True,moment_numpy_oracle_passed=True,paired_gradient_and_baseline_passed=True))
        timings.append(dict(model=name,preparation_seconds=prep,audit_seconds=audittime,diagnostic_seconds=seconds))
        del engines,e,ev;gc.collect();torch.cuda.empty_cache()
    dump(ROOT/'FINAL_STATUS.json',dict(status='complete',units=unit_count,timings=timings,total_seconds=time.perf_counter()-total_start,weight_updates=0,validation_evaluations=0,test_evaluations=0,diagnostic_holdout_evaluations=0))
if __name__=='__main__':main()
