"""Frozen final-accuracy confirmation of forward-only moment-ranked ternary updates."""
import ast,csv,gc,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,SHAPES,initial,setup,datasets,checkpoint,dump
from row_score_moment_engine import RowScoreMomentEngine
from activation_evaluator import ActivationEvaluator,evaluate_activation
from audit_v60_e122 import audit
ROOT=HERE/'results/e122-v60-20260921'
REFS=[.981,.985,.983]
def sync():torch.cuda.synchronize()
def build(batch,radius,beta,eval_batch):
    pool=torch.cuda.graph_pool_handle()
    es=[RowScoreMomentEngine(l,batch=batch,radius=radius,activation='relu',pool=pool,power=1) for l in range(16)]
    assert all(e.radius==radius and e.beta==beta for e in es)
    return es,ActivationEvaluator(7,eval_batch,activation='relu'),ActivationEvaluator(2,eval_batch,activation='relu'),pool

def snapshot():
    src=ROOT/'sources';src.mkdir(parents=True,exist_ok=True);todo=[Path(__file__).stem];seen=set()
    while todo:
        n=todo.pop()
        if n in seen:continue
        seen.add(n);p=HERE/(n+'.py');text=p.read_text();q=src/p.name
        if q.exists():assert q.read_text()==text
        else:q.write_text(text)
        for node in ast.walk(ast.parse(text)):
            names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
            for k in names:
                if k and (HERE/(k.split('.')[0]+'.py')).exists():todo.append(k.split('.')[0])
    for n in ['E122_FINAL_PROTOCOL.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:
        p=HERE/n;q=src/n
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    decision=HERE/'results/e70-v60-20260920/RESAMPLING_STATUS.json';q=src/'E70_RESAMPLING_STATUS.json'
    if q.exists():assert q.read_bytes()==decision.read_bytes()
    else:q.write_bytes(decision.read_bytes())
    for n in ['e120','e121']:
        p=HERE/f'results/{n}-v60-20260921/FINAL_DECISION.json';q=src/f'{n.upper()}_FINAL_DECISION.json'
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    dump(ROOT/'source_hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir() if p.is_file()})

@torch.no_grad()
def preflight(data,stages):
    marker=ROOT/'preflight.json'
    if marker.exists():assert json.loads(marker.read_text())['passed'];return
    begin=time.perf_counter();ck=torch.load(HERE/'results/e71-v60-20260920/trajectories/s0/best.pt',map_location='cpu',weights_only=False)
    c,s=ck['codes'].cuda(),ck['scales'].cuda();x,y=data[0]
    for b,radius,beta,eb in sorted(set((st['batch'],st['radius'],st['beta'],st['eval_batch']) for st in stages)):
        out=ROOT/'audits'/f'b{b}-r{radius}-beta{beta}-eval{eb}';out.mkdir(parents=True,exist_ok=True)
        es,select,guard,pool=build(b,radius,beta,eb);audit(es,select,guard,c,s,x,y,b,False,out)
        print('E122 PREFLIGHT',b,'passed',flush=True)
        del es,select,guard,pool;gc.collect();torch.cuda.empty_cache()
    dump(marker,dict(passed=True,seconds=time.perf_counter()-begin,peak_gpu_bytes=torch.cuda.max_memory_allocated(),test_evaluations=0))

@torch.no_grad()
def train(seed,data,data_seconds,stages):
    out=ROOT/'trajectories'/f's{seed}'
    if (out/'summary.json').exists():return json.loads((out/'summary.json').read_text())
    if out.exists():raise RuntimeError('Incomplete trajectory; inspect and resume explicitly, do not overwrite')
    out.mkdir(parents=True);setup(seed);prep_start=time.perf_counter()
    c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0];stageid=0;batch=stages[0]['batch']
    es,select,guard,pool=build(batch,stages[0]['radius'],stages[0]['beta'],stages[0]['eval_batch'])
    cfg=dict(experiment='E122-row-normalization-final',seed=seed,max_seconds=7200,stages=stages,activation='relu',original_initialization=True,reference_validation_accuracy=REFS[seed],first_beta_by_stage=[st["beta"] for st in stages],row_normalization_power=1,second_beta=.99,initial_radius=.05,epsilon=1e-8,test_evaluations=0)
    dump(out/'config.json',cfg)
    v=evaluate_activation(c,s,data[1],'relu');best=v['loss'];beststep=0
    def save(name,step,seconds,**extras):
        checkpoint(out/name,c,s,cfg,step,validation=v,seconds=seconds,evidence=[e.state_dict() for e in es],**extras)
    save('initial.pt',0,0.);save('best.pt',0,0.);sync();prep=time.perf_counter()-prep_start
    dr=np.random.default_rng(745000+seed);vr=np.random.default_rng(746000+seed)
    step=accepted=changes=work=0;last_eval=0.;stage_start=0.;stage_costs=[];stop='budget'
    hist=[dict(step=0,seconds=0.,stage=0,batch=batch,accuracy=v['accuracy'],loss=v['loss'],best_loss=best,accepted=0,changes=0,work=0)]
    start=time.perf_counter()
    with (out/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(hist[0]));writer.writeheader();writer.writerow(hist[0]);f.flush()
        while True:
            elapsed=time.perf_counter()-start
            if stageid+1<len(stages) and elapsed>=stages[stageid+1]['start']:
                save(f'stage-{stageid}-end.pt',step,elapsed,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
                state=[e.state_dict() for e in es]
                if step:del targets,base,local
                del es,select,guard,pool;gc.collect();torch.cuda.empty_cache()
                stageid+=1;st=stages[stageid];batch=st['batch'];begin=time.perf_counter();es,select,guard,pool=build(batch,st['radius'],st['beta'],st['eval_batch'])
                if not st['reset']:
                    for e,a in zip(es,state):
                        e.first.copy_(a['first']);e.second.copy_(a['second']);e.t=a['t']
                        assert torch.equal(e.first.cpu(),a['first']) and torch.equal(e.second.cpu(),a['second'])
                del state;sync();stage_start=time.perf_counter()-start
                stage_costs.append(dict(stage=stageid,preparation_seconds=time.perf_counter()-begin,clock_seconds=stage_start))
                print('E122 STAGE',seed,stageid,batch,round(stage_start,2),flush=True)
            step+=1;l=(step-1)%16;b=batch;eb=stages[stageid]['eval_batch'];ids=dr.choice(len(x),b+2*eb,replace=False);pi,si,gi=ids[:b],ids[b:b+eb],ids[b+eb:]
            targets=es[l].propose(c,s,x[pi],y[pi],vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
            losses=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(losses.argmin());local=targets[k];n=int((local!=base).sum())
            assert local.dtype==torch.int8 and bool((local.abs()<=1).all()) and bool(((local-base).abs()<=1).all()) and n<=[0,1,2,4,8,16,32][k]
            work+=b*16+2*SHAPES[l][0]*b*(15-l)+7*eb*16
            if n:
                gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*eb*16
                if gl[1]<gl[0]:c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n
            sync();elapsed=time.perf_counter()-start
            boundary=stageid+1<len(stages) and elapsed>=stages[stageid+1]['start']
            if elapsed-last_eval>=30 or boundary or elapsed>=7200:
                v=evaluate_activation(c,s,data[1],'relu')
                if v['loss']<best-1e-7:
                    best=v['loss'];beststep=step;save('best.pt',step,elapsed)
                row=dict(step=step,seconds=elapsed,stage=stageid,batch=b,accuracy=v['accuracy'],loss=v['loss'],best_loss=best,accepted=accepted,changes=changes,work=work)
                hist.append(row);writer.writerow(row);f.flush();last_eval=elapsed;dump(out/'progress.json',row)
                print('E122',seed,round(elapsed,1),v['accuracy'],v['loss'],'best CE',best,flush=True)
                before=[r for r in hist if r['seconds']<=elapsed-600]
                if elapsed>=1500 and stageid==len(stages)-1 and elapsed-stage_start>=600 and before:
                    prev=before[-1]['best_loss']
                    if (prev-best)/prev<.001:stop='frozen_plateau_rule';break
            if elapsed>=7200:break
        save('last.pt',step,time.perf_counter()-start,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate_activation(ck['codes'],ck['scales'],data[1],'relu');assert abs(bv['loss']-best)<1e-6
    passed=bv['accuracy']>REFS[seed]
    summary=dict(status='complete',config=cfg,stop_reason=stop,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,data_seconds=data_seconds,stage_costs=stage_costs,matched_ste_seed_pass=passed,test_evaluations=0)
    dump(out/'summary.json',summary);print('E122 COMPLETE',seed,json.dumps(summary),flush=True)
    del es,select,guard,pool;gc.collect();torch.cuda.empty_cache();return summary

@torch.no_grad()
def main():
    assert json.loads((HERE/'results/e64-v60-20260920/REPLICATION_STATUS.json').read_text())['passed']
    assert json.loads((HERE/'results/e65-v60-20260920/REPLICATION_STATUS.json').read_text())['passed']
    decision=json.loads((HERE/'results/e70-v60-20260920/RESAMPLING_STATUS.json').read_text());assert decision['passed']
    stages=[dict(start=0,batch=128,eval_batch=128,radius=.05,beta=.9,reset=True),dict(start=30,batch=512,eval_batch=512,radius=.05,beta=.9,reset=True),dict(start=900,batch=8192,eval_batch=8192,radius=.01,beta=.9,reset=True)]
    assert json.loads((HERE/'results/e120-v60-20260921/FINAL_DECISION.json').read_text())['status']=='passed_short_replication'
    assert json.loads((HERE/'results/e121-v60-20260921/FINAL_DECISION.json').read_text())['status']=='passed_short_replication'
    assert json.loads((HERE/'row_score_cpu_audit.json').read_text())['passed']
    assert (HERE/'E122_FINAL_PROTOCOL.md').exists();snapshot()
    setup();start=time.perf_counter();data=datasets();sync();data_seconds=time.perf_counter()-start
    preflight(data,stages)
    for seed in range(3):
        result=train(seed,data,data_seconds,stages)
        if not result['matched_ste_seed_pass']:
            dump(ROOT/'FINAL_STATUS.json',dict(status='failed_matched_ste_seed',seed=seed,remaining_long_seeds_skipped=True,adopted=False,test_evaluations=0));return
    dump(ROOT/'FINAL_STATUS.json',dict(status='matched_three_ste_seeds_passed_pending_extra_seeds_and_test',adopted=False,test_evaluations=0))
if __name__=='__main__':main()
