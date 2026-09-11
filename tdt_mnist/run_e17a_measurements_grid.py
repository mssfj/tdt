"""E17a candidate-pair budget comparison with frozen training decisions."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import concurrent.futures
import csv
import json
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import train
import run_e17a_multifire as base
from allocation_engines import private_function
from gpu_evaluation_engines import schedule
from gpu_graph_optimizations import RecordedEvaluator,capture,compact_epoch

HERE=Path(__file__).resolve().parent
if HERE.name=='sources':HERE=Path(__file__).resolve().parents[3]
base.HERE=HERE
OLD=HERE/'results/e17a-multifire-b128-20260911-r2'
CONTROL=HERE/'results/e17a-multifire-length-grid-20260911'
DEFAULT=HERE/'results/e17a-measurements-grid-20260911'
KS=(1,8,16,32)
PAIRS=(16,32,128)
LENGTH={16:12000,32:6000,128:3000}
PRIMARY={16:12000,32:6000,64:3000,128:1500}


class VariableEvaluator(RecordedEvaluator):
    def __init__(self,model,x,y,K):
        super().__init__(model,x,y,'gpu_batched')
        self.K=K;self.n=2*K;self.batch_size=128
        self.indices=torch.arange(128,device='cuda')
        self.batches=torch.zeros((K,128),dtype=torch.int64,device='cuda')
        self.candidate_codes=self.codes[:128].expand(self.n,128).clone()
        capture(self);self.mode='gpu_graph'

    def prepared(self):
        weights=self.base.expand(self.n,-1).clone()
        weights[:,self.indices]=self.candidate_codes.float()*self.scales[self.indices]
        x=self.x[self.batches].repeat_interleave(2,dim=0)
        y=self.y[self.batches].repeat_interleave(2,dim=0)
        return weights,x,y

    def parallel(self):
        weights,x,y=self.prepared()
        def linear(x,l):
            w=weights[:,self.offsets[l]:self.offsets[l+1]].view(self.n,*self.shapes[l])
            return torch.bmm(self.q(x),w.transpose(1,2))
        h=linear(x,0)
        for b in range(self.blocks):h=h+linear(F.relu(linear(self.norm(h),1+2*b)),2+2*b)
        logits=linear(self.norm(h),len(self.shapes)-1)
        return F.cross_entropy(logits.reshape(-1,10),y.flatten(),reduction='none').view(self.n,self.batch_size).mean(1)

    def sequential(self):
        weights,x,y=self.prepared();losses=[]
        for p in range(self.n):
            def linear(z,l):return F.linear(self.q(z),weights[p,self.offsets[l]:self.offsets[l+1]].view(self.shapes[l]))
            h=linear(x[p],0)
            for b in range(self.blocks):h=h+linear(F.relu(linear(self.norm(h),1+2*b)),2+2*b)
            logits=linear(self.norm(h),len(self.shapes)-1)
            losses.append(F.cross_entropy(logits,y[p]))
        return torch.stack(losses)


def settings(seed,k,K,data):
    a=base.settings(seed,k,data);a.measurements=K;a.steps=LENGTH.get(K,3000)
    return a


def preflight(root,data):
    base.initialize()
    (x,y),(vx,vy),_=base.load_data(settings(0,1,64,data),torch.device('cpu'))
    previous=json.loads((OLD/'preflight.json').read_text())
    rows=[];initials=[]
    for seed in range(3):
        initial=base.evaluate(base.ResidualTDT(seed,8,76,'a8'),vx,vy)
        expected=next(r['initial_validation'] for r in previous['runs'] if r['seed']==seed)
        assert initial==expected
        initials.append(dict(seed=seed,validation=initial))
        for K in (16,32,64,128):
            for k in KS:
                for state in ('initial','trained'):
                    a=settings(seed,k,K,data);m=base.ResidualTDT(seed,8,76,'a8')
                    s=.02
                    if state=='trained':
                        saved=torch.load(OLD/'runs'/f'b128-k{k}-seed{seed}'/'model.pt',map_location='cpu',weights_only=False)
                        m.weights.copy_(saved['weights']);s=saved['scale']
                    ev=VariableEvaluator(m,x,y,K)
                    legacy=base.Evaluator128(m,x,y) if K==64 else None
                    g,bg=base.generators(seed)
                    for step in range(3):
                        rg=torch.Generator().set_state(g.get_state());rbg=torch.Generator().set_state(bg.get_state())
                        plan=schedule(m,x,a,rg,rbg)
                        result,_=compact_epoch(m,x,y,a,g,s,bg,ev)
                        losses=ev.last_losses.clone()
                        assert losses.shape==(2*K,)
                        assert torch.equal(plan.indices,ev.last_plan.indices) and torch.equal(plan.codes,ev.last_plan.codes) and torch.equal(plan.batches,ev.last_plan.batches)
                        ev.mode='gpu_batched';eager,_=ev.evaluate(m,plan);ev.mode='gpu_graph'
                        assert torch.equal(losses,eager)
                        if legacy is not None:
                            ref_losses,_=legacy.evaluate(m,plan);assert torch.equal(losses,ref_losses)
                        cursor=0
                        def recorded_loss(model,bx,by,weights=None):
                            nonlocal cursor
                            assert torch.equal(weights[plan.indices],plan.codes[cursor])
                            assert torch.equal(bx,x[plan.batches[cursor//2]]) and torch.equal(by,y[plan.batches[cursor//2]])
                            value=losses[cursor];cursor+=1;return value
                        reference=private_function(train.epoch,{'loss':recorded_loss})(m,x,y,a,rg,s,rbg)
                        assert cursor==2*K
                        assert torch.equal(result[0],reference[0]) and torch.equal(result[1],reference[1])
                        assert result[2]==reference[2] and result[3]==reference[3]
                        assert torch.equal(g.get_state(),rg.get_state()) and torch.equal(bg.get_state(),rbg.get_state())
                        m.weights.copy_(result[0]);s=result[3]
                    rows.append(dict(K=K,k=k,seed=seed,state=state,intervals=3,graph_eager_equal=True,original_epoch_equal=True,legacy_K64_equal=K==64))
                    del ev,legacy;torch.cuda.empty_cache()
        print(f'Preflight seed {seed} passed',flush=True)
    base.dump(root/'preflight.json',dict(passed=True,intervals=288,checks=rows,initial_validation=initials,test_evaluated=False))


def worker(root,data,K,k,seed):
    base.initialize();a=settings(seed,k,K,data);steps=LENGTH[K];endpoints=sorted(set((3000,PRIMARY[K])))
    m=base.ResidualTDT(seed,8,76,'a8');out=root/'runs'/f'K{K}-k{k}-seed{seed}';out.mkdir(parents=True,exist_ok=False)
    cfg={key:str(v) if isinstance(v,Path) else v for key,v in vars(a).items()}
    cfg.update(architecture='E17a',blocks=8,width=76,num_params=100016,shapes=m.shapes,layer_scales=m.scales,
               activation_precision='a8',hidden_activation='relu',stream_dtype='float32',engine='variable_K_gpu_graph_cpu_compact',
               candidate_device='cuda',evaluation_device='cpu',endpoints=endpoints,source_manifest_sha256=base.sha(root/'manifest.json'))
    base.dump(out/'config.json',cfg)
    (x,y),(vx,vy),(tx,ty)=base.load_data(a,m.device)
    g,bg=base.generators(seed);s=.02
    initial,signals,activations,ratios=base.observe(m,vx,vy,0)
    expected=next(r['validation'] for r in json.loads((root/'preflight.json').read_text())['initial_validation'] if r['seed']==seed)
    assert initial==expected;base.dump(out/'initial_validation.json',initial)
    pr=base.probes(m,x,y,seed,'initial');base.write_csv(out/'probes.csv',pr)
    ev=VariableEvaluator(m,x,y,K)
    losses=np.lib.format.open_memmap(out/'candidate_losses.npy',mode='w+',dtype='float32',shape=(steps,2*K))
    abs_y=np.lib.format.open_memmap(out/'abs_y.npy',mode='w+',dtype='float32',shape=(steps,K))
    selected=np.lib.format.open_memmap(out/'selected_indices.npy',mode='w+',dtype='int32',shape=(steps,128))
    start=time.perf_counter();total=0;hist={};endpoint_validation={}
    with (out/'metrics.csv').open('w',newline='') as mf,(out/'firing.csv').open('w',newline='') as ff,(out/'layer_metrics.csv').open('w',newline='') as lf:
        mw=lw=None;fw=csv.DictWriter(ff,fieldnames=['step','action']);fw.writeheader()
        for step in range(1,steps+1):
            (proposal,indices,stats,new_s),timing=compact_epoch(m,x,y,a,g,s,bg,ev)
            values=np.asarray(stats.pop('abs_y_values'),dtype=np.float32)
            losses[step-1]=ev.last_losses.numpy();abs_y[step-1]=values;selected[step-1]=indices.numpy()
            changed=(proposal!=m.weights).nonzero().flatten()
            assert len(changed)==stats['fires'] and len(changed)<=k
            assert bool(torch.all((proposal[changed].int()-m.weights[changed].int()).abs()==1))
            fw.writerow(dict(step=step,action=';'.join(f'{int(i)}:{int(proposal[i])}' for i in changed)))
            for event in base.layer_events(m,proposal,indices):
                row=dict(step=step,**event)
                if lw is None:lw=csv.DictWriter(lf,fieldnames=list(row));lw.writeheader()
                lw.writerow(row)
            for key,val in stats.pop('counter_histogram').items():hist[key]=hist.get(key,0)+val
            total+=len(changed);m.weights.copy_(proposal);s=new_s
            row=dict(step=step,elapsed_seconds=time.perf_counter()-start,train_candidate_forward_equivalents=step*2*K,
                     total_fires=total,abs_y_mean=float(values.astype('float64').mean()),val_loss=None,val_accuracy=None,**timing,**stats)
            if step%500==0:
                gs,bs=g.get_state().clone(),bg.get_state().clone()
                final,sr,ar,rr=base.observe(m,vx,vy,step);signals.extend(sr);activations.extend(ar);ratios.extend(rr)
                row.update(val_loss=final['loss'],val_accuracy=final['accuracy'])
                for name,records in [('signal',signals),('activation',activations),('rms_ratios',ratios)]:base.write_csv(out/f'{name}.csv',records)
                checkpoint=dict(weights=m.weights,step=step,scale=s,generator=g.get_state(),batch_generator=bg.get_state(),config=cfg)
                torch.save(checkpoint,out/'checkpoint.pt')
                if step in endpoints:
                    torch.save(checkpoint,out/f'model-step{step}.pt');endpoint_validation[step]=final
                assert torch.equal(gs,g.get_state()) and torch.equal(bs,bg.get_state())
                losses.flush();abs_y.flush();selected.flush()
                base.dump(out/'progress.json',dict(K=K,k=k,seed=seed,step=step,target=steps,validation=final,total_fires=total,elapsed_seconds=time.perf_counter()-start))
                print(f'K={K} k={k} seed={seed} step={step}/{steps} val={final["accuracy"]:.3%} mean_fires={total/step:.3f}',flush=True)
            if mw is None:mw=csv.DictWriter(mf,fieldnames=list(row));mw.writeheader()
            mw.writerow(row);mf.flush();ff.flush();lf.flush()
    losses.flush();abs_y.flush();selected.flush();elapsed=time.perf_counter()-start
    pr.extend(base.probes(m,x,y,seed,'final'));base.write_csv(out/'probes.csv',pr)
    # Both tests occur after all prescribed training. Neither can steer learning.
    for endpoint in endpoints:
        saved=torch.load(out/f'model-step{endpoint}.pt',map_location='cpu',weights_only=False)
        m.weights.copy_(saved['weights']);test=base.evaluate(m,tx,ty)
        base.dump(out/f'endpoint-{endpoint}.json',dict(K=K,k=k,b=128,seed=seed,steps=endpoint,
            validation=endpoint_validation[endpoint],test=test,test_evaluations=1,forward_equivalents=endpoint*2*K))
    base.dump(out/'summary.json',dict(K=K,k=k,seed=seed,steps=steps,endpoints=endpoints,status='success',
        test_evaluations=len(endpoints),total_fires=total,forward_equivalents=steps*2*K,elapsed_seconds=elapsed,counter_histogram=hist))
    print(f'COMPLETE K={K} k={k} seed={seed}; endpoint tests saved',flush=True)


def audit_run(root,K,k,seed,vx,vy):
    out=root/'runs'/f'K{K}-k{k}-seed{seed}';steps=LENGTH[K];endpoints=sorted(set((3000,PRIMARY[K])))
    cfg=json.loads((out/'config.json').read_text());summary=json.loads((out/'summary.json').read_text())
    assert cfg['measurements']==K and cfg['max_fires']==k and cfg['block_size']==128 and cfg['steps']==steps and cfg['threshold']==8
    assert summary['steps']==steps and summary['test_evaluations']==2 and summary['forward_equivalents']==steps*2*K
    metrics=base.read_csv(out/'metrics.csv');actions=base.read_csv(out/'firing.csv');assert len(metrics)==len(actions)==steps
    loss=np.load(out/'candidate_losses.npy',mmap_mode='r');ys=np.load(out/'abs_y.npy',mmap_mode='r');idx=np.load(out/'selected_indices.npy',mmap_mode='r')
    assert loss.shape==(steps,2*K) and ys.shape==(steps,K) and idx.shape==(steps,128)
    assert np.isfinite(loss).all() and np.array_equal(abs(loss[:,::2]-loss[:,1::2]),ys)
    model=base.ResidualTDT(seed,8,76,'a8');weights=model.weights.clone();scale=.02;total=0;fires=[];sat=[];rows=[];intervals=[];curves=[]
    for step,(r,act) in enumerate(zip(metrics,actions),1):
        assert int(r['step'])==int(act['step'])==step and int(r['train_candidate_forward_equivalents'])==step*2*K
        assert float(r['scale'])==scale
        scale=max(1e-5,.9*scale+.1*float(np.sort(ys[step-1])[K//2]))
        changes=[] if not act['action'] else [tuple(map(int,p.split(':'))) for p in act['action'].split(';')]
        active=set(map(int,idx[step-1]));assert len(active)==128
        assert len(set(i for i,v in changes))==len(changes)==int(r['fires'])<=k
        for i,v in changes:
            assert i in active and v in (-1,0,1) and abs(int(weights[i])-v)==1
            weights[i]=v
        f=len(changes);total+=f;fires.append(f);sat.append(float(r['saturation_rate']));assert total==int(r['total_fires'])
        intervals.append(dict(K=K,k=k,seed=seed,step=step,forward_equivalents=step*2*K,fires=f,total_fires=total))
        if r['val_accuracy']:curves.append(dict(K=K,k=k,seed=seed,step=step,forward_equivalents=step*2*K,validation_percent=float(r['val_accuracy'])*100,validation_loss=float(r['val_loss'])))
        if step in endpoints:
            saved=torch.load(out/f'model-step{step}.pt',map_location='cpu',weights_only=False)
            assert saved['weights'].dtype==torch.int8 and saved['weights'].numel()==100016
            assert saved['step']==step and torch.equal(saved['weights'],weights) and saved['scale']==scale
            model.weights.copy_(weights);e=json.loads((out/f'endpoint-{step}.json').read_text())
            assert e['test_evaluations']==1 and e['forward_equivalents']==step*2*K and e['steps']==step
            assert base.evaluate(model,vx,vy)==e['validation']
            assert e['validation']==dict(loss=float(r['val_loss']),accuracy=float(r['val_accuracy']))
            rows.append(dict(K=K,k=k,seed=seed,steps=step,source='new_checkpoint',test_percent=e['test']['accuracy']*100,
                validation_percent=e['validation']['accuracy']*100,validation_loss=e['validation']['loss'],
                forward_equivalents=step*2*K,mean_fires=statistics.mean(fires),total_fires=total,cap_percent=100*fires.count(k)/step,
                zero_fire_percent=100*fires.count(0)/step,saturation_rate=statistics.mean(sat)))
    assert total==summary['total_fires']
    assert sum(int(r['fires']) for r in base.read_csv(out/'layer_metrics.csv'))==total
    assert [int(r['step']) for r in metrics if r['val_accuracy']]==list(range(500,steps+1,500))
    cp=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
    assert cp['step']==steps and torch.equal(cp['weights'],weights) and cp['scale']==scale
    return rows,intervals,curves


def report(root,data):
    base.setup();status=json.loads((root/'status.json').read_text());assert status['training_complete'] and status['completed']==36
    man=json.loads((root/'manifest.json').read_text())
    for n,h in man['sources'].items():assert base.sha(root/'sources'/n)==h
    for n,h in man['data'].items():assert base.sha(data/'MNIST/raw'/n)==h
    for n,h in man['control_artifacts'].items():assert base.sha(CONTROL/n)==h
    _,(vx,vy),_=base.load_data(settings(0,1,64,data),torch.device('cpu'))
    rows=[];intervals=[];curves=[]
    for K in PAIRS:
        for k in KS:
            for seed in range(3):
                r,i,c=audit_run(root,K,k,seed,vx,vy);rows.extend(r);intervals.extend(i);curves.extend(c)
    for k in KS:
        for seed in range(3):
            out=CONTROL/'length-3000/runs'/f'b128-k{k}-seed{seed}'
            s=json.loads((out/'summary.json').read_text());metrics=base.read_csv(out/'metrics.csv');fires=[int(r['fires']) for r in metrics]
            rows.append(dict(K=64,k=k,seed=seed,steps=3000,source='historical_K64',test_percent=s['test']['accuracy']*100,
                validation_percent=s['final_validation']['accuracy']*100,validation_loss=s['final_validation']['loss'],forward_equivalents=384000,
                mean_fires=statistics.mean(fires),total_fires=sum(fires),cap_percent=100*fires.count(k)/3000,
                zero_fire_percent=100*fires.count(0)/3000,saturation_rate=statistics.mean(float(r['saturation_rate']) for r in metrics)))
    agg=[];effects=[];fire_effects=[]
    for comparison in ('equal_forward','equal_intervals'):
        for K in (16,32,64,128):
            step=PRIMARY[K] if comparison=='equal_forward' else 3000
            for k in KS:
                rs=[r for r in rows if r['K']==K and r['k']==k and r['steps']==step];assert len(rs)==3
                a=dict(comparison=comparison,K=K,k=k,steps=step,forward_equivalents=step*2*K,source=rs[0]['source'])
                for key in ('test_percent','validation_percent','validation_loss','mean_fires','total_fires','cap_percent','zero_fire_percent','saturation_rate'):
                    a[key+'_mean']=statistics.mean(r[key] for r in rs);a[key+'_sd']=statistics.stdev(r[key] for r in rs)
                agg.append(a)
                delta=[r['test_percent']-next(p['test_percent'] for p in rows if p['K']==64 and p['k']==k and p['seed']==r['seed']) for r in rs]
                effects.append(dict(comparison=comparison,K=K,k=k,steps=step,mean_delta_vs_K64_pp=statistics.mean(delta),sd_delta_pp=statistics.stdev(delta),seed0_pp=delta[0],seed1_pp=delta[1],seed2_pp=delta[2],all_seeds_improve=all(d>0 for d in delta)))
                delta=[r['test_percent']-next(p['test_percent'] for p in rows if p['K']==K and p['k']==1 and p['steps']==step and p['seed']==r['seed']) for r in rs]
                fire_effects.append(dict(comparison=comparison,K=K,k=k,steps=step,mean_delta_vs_k1_pp=statistics.mean(delta),sd_delta_pp=statistics.stdev(delta),seed0_pp=delta[0],seed1_pp=delta[1],seed2_pp=delta[2],all_seeds_improve=all(d>0 for d in delta)))
    for name,records in [('per_endpoint',rows),('aggregate',agg),('paired_effects_vs_K64',effects),('paired_effects_vs_k1',fire_effects),('interval_fires',intervals),('learning_curves',curves)]:base.write_csv(root/f'{name}.csv',records)
    lines=['# E17a b128 候補対数K比較','', 'E17a構造・b128・閾値8・k1/8/16/32・3 seed。Kは候補対数、1区間のforward相当は2K。±は3 seedの標本SD。K64は保存済み対照。']
    for comparison,title in (('equal_forward','主比較: 384,000候補forward/run'),('equal_intervals','補助比較: 全Kで3,000区間')):
        lines+=['',title,'','| K | 区間数 | k1 test % | k8 test % | k16 test % | k32 test % |','|---:|---:|---:|---:|---:|---:|']
        for K in (16,32,64,128):
            rs=[next(r for r in agg if r['comparison']==comparison and r['K']==K and r['k']==k) for k in KS]
            lines.append(f'| {K} | {rs[0]["steps"]} | '+' | '.join(f'{r["test_percent_mean"]:.3f} ± {r["test_percent_sd"]:.3f}' for r in rs)+' |')
        lines+=['','| K | k | 平均実発火数/区間 | 上限到達率 % | 0発火率 % | 飽和率 |','|---:|---:|---:|---:|---:|---:|']
        for a in (r for r in agg if r['comparison']==comparison):
            lines.append(f'| {a["K"]} | {a["k"]} | {a["mean_fires_mean"]:.3f} | {a["cap_percent_mean"]:.3f} | {a["zero_fire_percent_mean"]:.3f} | {a["saturation_rate_mean"]:.6f} |')
    lines+=['','新規36学習run・72終点モデル評価、252,000区間、18,432,000学習forward相当。2終点は同じ学習系列の保存モデルであり独立runではない。各終点testは全予定学習終了後に1回だけ実施。K64の12保存結果は再評価なし。',
        '', '監査: 全252,000区間の候補差・S更新・合法遷移・上限・行列発火総数、72終点の最終重み再構成とvalidation再現、ソース/データ/対照ハッシュを確認。事前検証288区間でGraph/eager損失、元epoch判断・S・乱数一致。K64の新旧GPU評価器も一致。全学習forwardの独立再実行やtest再評価なし。',
        '', 'Kを変えても閾値8・C8容量127・SのEMA係数0.1は固定。主比較では区間数と更新機会数が異なり、補助比較では候補評価予算が異なる。実更新数、共有環境下の時間、FLOPsを揃えた比較ではない。KによりBMMバッチ次元も変わる。統計的有意差、最適K/k、総コスト優位の保証はしない。',
        '', '詳細: aggregate.csv、per_endpoint.csv、paired_effects_vs_K64.csv、paired_effects_vs_k1.csv、interval_fires.csv、learning_curves.csv、audit.json。比較図: comparison.png / comparison.svg。']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    plot(root,agg)
    base.dump(root/'audit.json',dict(passed=True,training_runs=36,new_endpoint_evaluations=72,reused_control_results=12,intervals=252000,
        training_forward_equivalents=18432000,endpoint_weights_reconstructed=True,validation_all_equal=True,source_data_control_hashes_equal=True,
        test_reevaluated=False,full_forward_recomputed=False))
    base.dump(root/'status.json',dict(complete=True,training_complete=True,completed=36,expected=36))
    base.dump(root/'artifacts_sha256.json',{str(p.relative_to(root)):base.sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifacts_sha256.json'})
    print('\n'.join(lines),flush=True)


def plot(root,agg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for row,comparison in enumerate(('equal_forward','equal_intervals')):
        for k,color in zip(KS,('#556575','#14866d','#3276bb','#b36724')):
            rs=[next(a for a in agg if a['comparison']==comparison and a['K']==K and a['k']==k) for K in (16,32,64,128)]
            for col,key,label in ((0,'test_percent','Test accuracy (%)'),(1,'mean_fires','Actual updates / interval')):
                axes[row,col].errorbar(range(4),[a[key+'_mean'] for a in rs],yerr=[a[key+'_sd'] for a in rs],marker='o',color=color,label=f'k={k}',capsize=3)
                axes[row,col].set(xticks=range(4),xticklabels=['16','32','64','128'],xlabel='Candidate pairs K',ylabel=label,
                    title=('384,000 candidate forwards' if row==0 else '3,000 intervals'))
                axes[row,col].grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('E17a · b=128 · threshold=8 · mean ± sample SD (3 seeds; K64 reused)')
    fig.savefig(root/'comparison.png',dpi=160);fig.savefig(root/'comparison.svg');plt.close(fig)


def run(root,data):
    root.mkdir(parents=True,exist_ok=False);sources=root/'sources';sources.mkdir()
    oldman=json.loads((OLD/'manifest.json').read_text())
    for n,h in oldman['sources'].items():
        assert base.sha(OLD/'sources'/n)==h;shutil.copy2(OLD/'sources'/n,sources/n)
    for n in ('run_e17a_measurements_grid.py','E17A_MEASUREMENTS_GRID_PROTOCOL.md'):shutil.copy2(HERE/n,sources/n)
    shutil.copy2(HERE/'E17A_MEASUREMENTS_GRID_PROTOCOL.md',root/'PROTOCOL.md')
    base.initialize()
    controls={str(p.relative_to(CONTROL)):base.sha(p) for p in (CONTROL/'length-3000/runs').glob('*/summary.json')}
    controls.update({str(p.relative_to(CONTROL)):base.sha(p) for p in (CONTROL/'length-3000/runs').glob('*/metrics.csv')})
    assert len(controls)==24
    man=dict(sources={p.name:base.sha(p) for p in sources.iterdir() if p.is_file()},data={p.name:base.sha(p) for p in (data/'MNIST/raw').glob('*-ubyte')},
        control_artifacts=controls,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        K=list(PAIRS),k=list(KS),b=128,seeds=[0,1,2],lengths=LENGTH,primary_endpoints=PRIMARY,workers=6,cpu_threads=1,
        git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip())
    assert man['data']==oldman['data'];base.dump(root/'manifest.json',man)
    cmd=[sys.executable,str(sources/'run_e17a_measurements_grid.py')];env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    subprocess.run(cmd+['preflight','--root',str(root),'--data',str(data)],check=True,env=env)
    lock=threading.Lock();done=[];active={};events=[]
    def status():base.dump(root/'status.json',dict(complete=False,training_complete=False,completed=len(done),expected=36,active=active))
    def job(condition):
        K,k,seed=condition;name=f'K{K}-k{k}-seed{seed}'
        command=cmd+['worker','--root',str(root),'--data',str(data),'--K',str(K),'--k',str(k),'--seed',str(seed)]
        base.dump(root/'commands'/f'{name}.json',command)
        with (root/f'{name}.log').open('w') as log:
            p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            with lock:
                active[name]=dict(K=K,k=k,seed=seed,pid=p.pid);events.append(dict(name=name,pid=p.pid,start=time.time()));status()
            code=p.wait()
        with lock:
            events.append(dict(name=name,end=time.time(),returncode=code));base.dump(root/'runtime_workers.json',dict(workers=6,events=events))
            if code:base.dump(root/'failure.json',dict(run=name,returncode=code));raise RuntimeError(f'{name}: {code}')
            done.append(name);del active[name];status();print(f'Completed {len(done)}/36: {name}',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(job,[(K,k,s) for K in PAIRS for s in range(3) for k in KS]))
    base.dump(root/'status.json',dict(complete=False,training_complete=True,completed=36,expected=36))
    subprocess.run(cmd+['report','--root',str(root),'--data',str(data)],check=True,env=env)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','preflight','worker','report'])
    p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--K',type=int,choices=PAIRS,default=16);p.add_argument('--k',type=int,choices=KS,default=1);p.add_argument('--seed',type=int,choices=range(3),default=0)
    a=p.parse_args()
    if a.mode=='run':run(a.root.resolve(),a.data.resolve())
    elif a.mode=='preflight':preflight(a.root,a.data)
    elif a.mode=='worker':worker(a.root,a.data,a.K,a.k,a.seed)
    else:report(a.root,a.data)
