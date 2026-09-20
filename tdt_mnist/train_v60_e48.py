"""Frozen finalist, from original initialization; no test access."""
import argparse,csv,gc,json,time
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,initial,setup,datasets,checkpoint,dump
from experiment_v60_e40 import sha
from suffix_direct_engine_v3 import DirectEngine
from activation_evaluator import ActivationEvaluator,evaluate_activation
ROOT=HERE/'results/e48-v60-20260920'
STAGES=[dict(start=0,batch=128,full=False),dict(start=30,batch=2048,full=True),dict(start=1800,batch=8192,full=True)]
def sync():torch.cuda.synchronize()
def build(stage):
    batch=stage['batch'];pool=torch.cuda.graph_pool_handle()
    engines=[DirectEngine(l,batch=batch,full_state=stage['full'],pool=pool) for l in range(16)]
    return engines,ActivationEvaluator(7,batch,activation='silu'),ActivationEvaluator(2,batch,activation='silu'),pool
@torch.no_grad()
def train(seed,data,data_seconds):
    out=ROOT/'trajectories'/f's{seed}'
    if (out/'summary.json').exists():return json.loads((out/'summary.json').read_text())
    if out.exists():raise RuntimeError('Incomplete finalist; inspect before resume '+str(out))
    out.mkdir(parents=True);prep_start=time.perf_counter();setup();c,s=initial(seed);c,s=c.cuda(),s.cuda();x,y=data[0]
    stageid=0;stage=STAGES[0];engines,select,guard,pool=build(stage);sync()
    cfg=dict(experiment='E48-final',seed=seed,max_seconds=7200,stages=STAGES,activation='silu',count=64,test_evaluations=0,original_initialization=True,protocol_sha256=sha(HERE/'E48_FINAL_PROTOCOL.md'))
    dump(out/'config.json',cfg);v=evaluate_activation(c,s,data[1],'silu');best=v['loss'];beststep=0
    checkpoint(out/'initial.pt',c,s,cfg,0,validation=v);checkpoint(out/'best.pt',c,s,cfg,0,validation=v)
    sync();prep=time.perf_counter()-prep_start
    dr=np.random.default_rng(745000+seed);vr=np.random.default_rng(746000+seed)
    step=accepted=changes=work=0;last_eval=0.;stage_start=0.;last_progress=0.;stop='budget';stage_costs=[]
    hist=[dict(step=0,seconds=0.,stage=0,batch=128,accuracy=v['accuracy'],loss=v['loss'],best_loss=best,accepted=0,changes=0,work=0)]
    start=time.perf_counter()
    with (out/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(hist[0]));writer.writeheader();writer.writerow(hist[0]);f.flush()
        while True:
            elapsed=time.perf_counter()-start
            if stageid+1<len(STAGES) and elapsed>=STAGES[stageid+1]['start']:
                checkpoint(out/f'stage-{stageid}-end.pt',c,s,cfg,step,validation=v,seconds=elapsed,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
                if step:del targets,base,local
                del engines,select,guard,pool;gc.collect();torch.cuda.empty_cache()
                stageid+=1;stage=STAGES[stageid];begin=time.perf_counter();engines,select,guard,pool=build(stage);sync()
                stage_start=time.perf_counter()-start;stage_costs.append(dict(stage=stageid,preparation_seconds=time.perf_counter()-begin,clock_seconds=stage_start))
                print('E48 stage',seed,stageid,stage,'clock',round(stage_start,2),flush=True)
            b=stage['batch'];step+=1;l=(step-1)%16;ids=dr.choice(len(x),3*b,replace=False);pi,si,gi=ids[:b],ids[b:2*b],ids[2*b:]
            targets=engines[l].propose(c,s,x[pi],y[pi],vr);ix=np.arange(OFF[l],OFF[l+1]);base=c[OFF[l]:OFF[l+1]]
            ls=select.losses(c,s,ix,targets.cpu().numpy(),x,y,np.tile(si,(7,1)));k=int(ls.argmin());local=targets[k];n=int((local!=base).sum())
            assert bool((local.abs()<=1).all()) and bool(((local-base).abs()<=(2 if stage['full'] else 1)).all()) and n<=[0,1,2,4,8,16,32][k]
            work+=b*16+129*b*(15-l)+7*b*16
            if n:
                gl=guard.losses(c,s,ix,torch.stack([base,local]).cpu().numpy(),x,y,np.tile(gi,(2,1)));work+=2*b*16
                if gl[1]<gl[0]:c[OFF[l]:OFF[l+1]]=local;accepted+=1;changes+=n
            sync();elapsed=time.perf_counter()-start
            boundary=stageid+1<len(STAGES) and elapsed>=STAGES[stageid+1]['start']
            if elapsed-last_eval>=30 or boundary or elapsed>=7200:
                v=evaluate_activation(c,s,data[1],'silu')
                if v['loss']<best-1e-7:
                    best=v['loss'];beststep=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v,seconds=elapsed)
                row=dict(step=step,seconds=elapsed,stage=stageid,batch=b,accuracy=v['accuracy'],loss=v['loss'],best_loss=best,accepted=accepted,changes=changes,work=work)
                hist.append(row);writer.writerow(row);f.flush();last_eval=elapsed;dump(out/'progress.json',row)
                print('E48',seed,round(elapsed,1),'step',step,'val',v['accuracy'],'CE',v['loss'],'best',best,flush=True)
                before=[r for r in hist if r['seconds']<=elapsed-900]
                if elapsed>=1800 and not boundary and elapsed-stage_start>=900 and before:
                    prev=before[-1]['best_loss']
                    if (prev-best)/prev<.001:stop='frozen_plateau_rule';break
            if elapsed>=7200:break
        checkpoint(out/'last.pt',c,s,cfg,step,validation=v,seconds=time.perf_counter()-start,data_rng=dr.bit_generator.state,direction_rng=vr.bit_generator.state)
    loop=time.perf_counter()-start
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);bv=evaluate_activation(ck['codes'],ck['scales'],data[1],'silu');assert abs(bv['loss']-best)<1e-6
    refs=json.loads((HERE/'direct_edge_adoption_reference.json').read_text())['rows'];ref=max([r for r in refs if int(r['seed'])==seed],key=lambda r:float(r['validation_accuracy']))
    passed=bv['accuracy']>float(ref['validation_accuracy']) and loop+prep+data_seconds<float(ref['lineage_seconds'])
    summary=dict(status='complete',config=cfg,stop_reason=stop,best_validation=bv,final_validation=v,best_step=beststep,steps=step,accepted=accepted,changes=changes,work=work,loop_seconds=loop,preparation_seconds=prep,data_seconds=data_seconds,stage_costs=stage_costs,reference=ref,matched_seed_pass=passed,test_evaluations=0)
    dump(out/'summary.json',summary);print('E48 COMPLETE',seed,json.dumps(summary),flush=True)
    del engines,select,guard,pool;gc.collect();torch.cuda.empty_cache();return summary
@torch.no_grad()
def main():
    assert json.loads((ROOT/'preflight.json').read_text())['passed']
    for p in [Path(__file__),HERE/'E48_FINAL_PROTOCOL.md',HERE/'suffix_direct_engine_v3.py',HERE/'forward_coordinate_engine_v2.py',HERE/'activation_evaluator.py',HERE/'direct_edge_adoption_reference.json']:
        q=ROOT/'sources'/p.name
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();t=time.perf_counter();data=datasets();sync();data_seconds=time.perf_counter()-t
    for seed in range(3):
        result=train(seed,data,data_seconds)
        if not result['matched_seed_pass']:
            dump(ROOT/'FINAL_STATUS.json',dict(status='failed_matched_seed',seed=seed,remaining_long_seeds_skipped=True,adopted=False,test_evaluations=0));return
    dump(ROOT/'FINAL_STATUS.json',dict(status='matched_three_seeds_passed_pending_additional_confirmation',adopted=False,test_evaluations=0))
if __name__=='__main__':main()
