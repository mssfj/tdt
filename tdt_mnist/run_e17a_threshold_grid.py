"""Threshold-only experiment using the unchanged K128 E17a worker."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import concurrent.futures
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
import train
import run_e17a_measurements_grid as engine
from allocation_engines import private_function
from gpu_evaluation_engines import schedule
from gpu_graph_optimizations import compact_epoch

base=engine.base
HERE=Path(__file__).resolve().parent
if HERE.name=='sources':HERE=Path(__file__).resolve().parents[3]
base.HERE=HERE
OLD=HERE/'results/e17a-measurements-grid-20260911'
DEFAULT=HERE/'results/e17a-K128-k32-threshold-grid-20260911'
THRESHOLDS=(10,12,14,16)
original_settings=engine.settings


def configure(threshold):
    def settings(seed,k,K,data):
        a=original_settings(seed,k,K,data);a.threshold=threshold;return a
    engine.settings=settings
    engine.PRIMARY[128]=3000


def preflight(root,data):
    base.initialize()
    (x,y),(vx,vy),_=base.load_data(original_settings(0,32,128,data),torch.device('cpu'))
    previous=json.loads((OLD/'preflight.json').read_text());initials=[];checks=[]
    for seed in range(3):
        initial=base.evaluate(base.ResidualTDT(seed,8,76,'a8'),vx,vy)
        expected=next(r['validation'] for r in previous['initial_validation'] if r['seed']==seed)
        assert initial==expected;initials.append(dict(seed=seed,validation=initial))
        oldrun=OLD/'runs'/f'K128-k32-seed{seed}'
        oldloss=np.load(oldrun/'candidate_losses.npy',mmap_mode='r')
        oldidx=np.load(oldrun/'selected_indices.npy',mmap_mode='r')
        oldmetrics=base.read_csv(oldrun/'metrics.csv')
        for threshold in (8,*THRESHOLDS):
            configure(threshold)
            a=engine.settings(seed,32,128,data);refargs=original_settings(seed,32,128,data)
            differences={key for key in vars(a) if vars(a)[key]!=vars(refargs)[key]}
            assert differences==({'threshold'} if threshold!=8 else set())
            for state in ('initial','trained'):
                m=base.ResidualTDT(seed,8,76,'a8');scale=.02
                if state=='trained':
                    cp=torch.load(oldrun/'model-step3000.pt',map_location='cpu',weights_only=False)
                    m.weights.copy_(cp['weights']);scale=cp['scale']
                ev=engine.VariableEvaluator(m,x,y,128);g,bg=base.generators(seed)
                for step in range(3):
                    rg=torch.Generator().set_state(g.get_state());rbg=torch.Generator().set_state(bg.get_state())
                    plan=schedule(m,x,a,rg,rbg)
                    result,_=compact_epoch(m,x,y,a,g,scale,bg,ev);losses=ev.last_losses.clone()
                    assert torch.equal(plan.indices,ev.last_plan.indices) and torch.equal(plan.codes,ev.last_plan.codes) and torch.equal(plan.batches,ev.last_plan.batches)
                    ev.mode='gpu_batched';eager,_=ev.evaluate(m,plan);ev.mode='gpu_graph';assert torch.equal(losses,eager)
                    cursor=0
                    def recorded_loss(model,bx,by,weights=None):
                        nonlocal cursor
                        assert torch.equal(weights[plan.indices],plan.codes[cursor])
                        assert torch.equal(bx,x[plan.batches[cursor//2]]) and torch.equal(by,y[plan.batches[cursor//2]])
                        value=losses[cursor];cursor+=1;return value
                    reference=private_function(train.epoch,{'loss':recorded_loss})(m,x,y,a,rg,scale,rbg)
                    assert cursor==256
                    assert torch.equal(result[0],reference[0]) and torch.equal(result[1],reference[1])
                    assert result[2]==reference[2] and result[3]==reference[3]
                    assert torch.equal(g.get_state(),rg.get_state()) and torch.equal(bg.get_state(),rbg.get_state())
                    if threshold==8 and state=='initial':
                        assert np.array_equal(losses.numpy(),oldloss[step]) and np.array_equal(plan.indices.numpy(),oldidx[step])
                        assert scale==float(oldmetrics[step]['scale'])
                    m.weights.copy_(result[0]);scale=result[3]
                checks.append(dict(threshold=threshold,seed=seed,state=state,intervals=3,passed=True))
                del ev;torch.cuda.empty_cache()
        print(f'Preflight seed {seed} passed',flush=True)
    base.dump(root/'preflight.json',dict(passed=True,intervals=90,checks=checks,initial_validation=initials,
        only_learning_setting_changed='threshold',historical_threshold8_prefix_equal=True,test_evaluated=False))


def worker(root,data,threshold,seed):
    configure(threshold)
    engine.worker(root/f'threshold-{threshold}',data,128,32,seed)


def collect(root,threshold,seed,vx,vy):
    historical=threshold==8
    out=(OLD if historical else root/f'threshold-{threshold}')/'runs'/f'K128-k32-seed{seed}'
    cfg=json.loads((out/'config.json').read_text());assert cfg['threshold']==threshold and cfg['measurements']==128 and cfg['max_fires']==32 and cfg['block_size']==128 and cfg['steps']==3000
    e=json.loads((out/'endpoint-3000.json').read_text());s=json.loads((out/'summary.json').read_text())
    assert e['test_evaluations']==1 and e['forward_equivalents']==768000 and e['steps']==3000
    assert s['test_evaluations']==(2 if historical else 1)
    metrics=base.read_csv(out/'metrics.csv');actions=base.read_csv(out/'firing.csv');assert len(metrics)==len(actions)==3000
    fires=[int(r['fires']) for r in metrics];intervals=[];curves=[]
    if not historical:
        loss=np.load(out/'candidate_losses.npy',mmap_mode='r');ys=np.load(out/'abs_y.npy',mmap_mode='r');indices=np.load(out/'selected_indices.npy',mmap_mode='r')
        assert loss.shape==(3000,256) and ys.shape==(3000,128) and indices.shape==(3000,128)
        assert np.isfinite(loss).all() and np.array_equal(abs(loss[:,::2]-loss[:,1::2]),ys)
        model=base.ResidualTDT(seed,8,76,'a8');weights=model.weights.clone();scale=.02;total=0
        for step,(r,act) in enumerate(zip(metrics,actions),1):
            assert int(r['step'])==int(act['step'])==step and int(r['train_candidate_forward_equivalents'])==256*step
            assert float(r['scale'])==scale
            scale=max(1e-5,.9*scale+.1*float(np.sort(ys[step-1])[64]))
            changes=[] if not act['action'] else [tuple(map(int,p.split(':'))) for p in act['action'].split(';')]
            active=set(map(int,indices[step-1]));assert len(active)==128
            assert len(set(i for i,v in changes))==len(changes)==fires[step-1]<=32
            for i,v in changes:
                assert i in active and v in (-1,0,1) and abs(int(weights[i])-v)==1
                weights[i]=v
            total+=len(changes);assert total==int(r['total_fires'])
        saved=torch.load(out/'model-step3000.pt',map_location='cpu',weights_only=False)
        cp=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert saved['weights'].dtype==torch.int8 and saved['weights'].numel()==100016
        assert saved['step']==cp['step']==3000 and saved['scale']==cp['scale']==scale
        assert torch.equal(weights,saved['weights']) and torch.equal(weights,cp['weights'])
        assert total==s['total_fires'] and sum(int(r['fires']) for r in base.read_csv(out/'layer_metrics.csv'))==total
        model.weights.copy_(weights);assert base.evaluate(model,vx,vy)==e['validation']
    assert [int(r['step']) for r in metrics if r['val_accuracy']]==list(range(500,3001,500))
    assert e['validation']==dict(loss=float(metrics[-1]['val_loss']),accuracy=float(metrics[-1]['val_accuracy']))
    for r in metrics:
        intervals.append(dict(threshold=threshold,seed=seed,step=int(r['step']),fires=int(r['fires']),total_fires=int(r['total_fires']),source='historical' if historical else 'new'))
        if r['val_accuracy']:curves.append(dict(threshold=threshold,seed=seed,step=int(r['step']),validation_percent=100*float(r['val_accuracy']),validation_loss=float(r['val_loss'])))
    row=dict(threshold=threshold,seed=seed,source='historical' if historical else 'new',test_percent=100*e['test']['accuracy'],
        validation_percent=100*e['validation']['accuracy'],validation_loss=e['validation']['loss'],mean_fires=statistics.mean(fires),
        total_fires=sum(fires),cap_percent=100*fires.count(32)/3000,zero_fire_percent=100*fires.count(0)/3000,
        saturation_rate=statistics.mean(float(r['saturation_rate']) for r in metrics))
    dist=[dict(threshold=threshold,seed=seed,fires=f,count=fires.count(f)) for f in range(33)]
    return row,intervals,curves,dist


def report(root,data):
    base.setup();status=json.loads((root/'status.json').read_text());assert status['training_complete'] and status['completed']==12
    man=json.loads((root/'manifest.json').read_text())
    for n,h in man['sources'].items():assert base.sha(root/'sources'/n)==h
    for n,h in man['data'].items():assert base.sha(data/'MNIST/raw'/n)==h
    for n,h in man['control_artifacts'].items():assert base.sha(OLD/n)==h
    _,(vx,vy),_=base.load_data(original_settings(0,32,128,data),torch.device('cpu'))
    rows=[];intervals=[];curves=[];distributions=[]
    for threshold in (8,*THRESHOLDS):
        for seed in range(3):
            r,i,c,d=collect(root,threshold,seed,vx,vy);rows.append(r);intervals.extend(i);curves.extend(c);distributions.extend(d)
    aggregate=[];effects=[]
    for threshold in (8,*THRESHOLDS):
        rs=[r for r in rows if r['threshold']==threshold];a=dict(threshold=threshold,source=rs[0]['source'])
        for key in ('test_percent','validation_percent','validation_loss','mean_fires','total_fires','cap_percent','zero_fire_percent','saturation_rate'):
            a[key+'_mean']=statistics.mean(r[key] for r in rs);a[key+'_sd']=statistics.stdev(r[key] for r in rs)
        aggregate.append(a)
        ds=[r['test_percent']-next(p['test_percent'] for p in rows if p['threshold']==8 and p['seed']==r['seed']) for r in rs]
        effects.append(dict(threshold=threshold,mean_delta_pp=statistics.mean(ds),sd_delta_pp=statistics.stdev(ds),seed0_pp=ds[0],seed1_pp=ds[1],seed2_pp=ds[2],all_seeds_improve=all(d>0 for d in ds)))
    for name,records in [('per_seed',rows),('aggregate',aggregate),('paired_effects_vs_threshold8',effects),('interval_fires',intervals),('learning_curves',curves),('firing_distribution',distributions)]:base.write_csv(root/f'{name}.csv',records)
    lines=['# E17a K128・k32 閾値比較','', 'E17a構造・b128・K128候補対・k32・3,000区間。閾値10/12/14/16を各3 seedで新規学習。閾値8は既存対照。±は3 seedの標本SD。', '',
        '| 閾値 | test % | 閾値8との差 pt | validation損失 | 平均発火数/区間 | 上限到達率 % | 0発火率 % |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for a,e in zip(aggregate,effects):
        lines.append(f'| {a["threshold"]} | {a["test_percent_mean"]:.3f} ± {a["test_percent_sd"]:.3f} | {e["mean_delta_pp"]:+.3f} ± {e["sd_delta_pp"]:.3f} | {a["validation_loss_mean"]:.6f} | {a["mean_fires_mean"]:.3f} | {a["cap_percent_mean"]:.3f} | {a["zero_fire_percent_mean"]:.3f} |')
    lines+=['', '新規12 run・36,000区間・9,216,000学習forward相当。各run最終test1回。前回の閾値8の3保存結果を再利用し、再学習・test再評価はしない。全15 seed行を集計。',
        '', '学習設定の変更は閾値のみ。前回のGPU評価・CPU候補生成/投票/順位/更新コードを無変更で継承し、今回は3,000区間だけをtest評価した。',
        '', '事前90区間のGraph/eager損失・元epoch判断/S/乱数一致、閾値8の前回先頭記録との一致を確認。全新規区間の候補差・S更新・合法遷移・上限・発火総数を監査し、最終重みを再構成。保存モデルvalidation、ソース/データ/対照ハッシュも一致。test再評価や全候補forwardの独立再実行なし。',
        '', '同一候補評価予算であり、実更新数・実時間・FLOPsは同一ではない。各条件3 seedの記述的比較であり、最適閾値・統計的有意差・個々の集合更新の期待降下を保証しない。',
        '', '詳細: per_seed.csv、aggregate.csv、paired_effects_vs_threshold8.csv、interval_fires.csv、learning_curves.csv、firing_distribution.csv、audit.json。図: comparison.png / comparison.svg。']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    plot(root,aggregate,curves)
    base.dump(root/'audit.json',dict(passed=True,new_runs=12,reused_runs=3,new_intervals=36000,new_forward_equivalents=9216000,
        final_weights_reconstructed=True,saved_validation_equal=True,source_data_control_hashes_equal=True,test_reevaluated=False,full_forward_recomputed=False))
    base.dump(root/'status.json',dict(complete=True,training_complete=True,completed=12,expected=12))
    base.dump(root/'artifacts_sha256.json',{str(p.relative_to(root)):base.sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifacts_sha256.json'})
    print('\n'.join(lines),flush=True)


def plot(root,aggregate,curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    thresholds=[a['threshold'] for a in aggregate]
    for ax,key,label in zip(axes[:2],('test_percent','mean_fires'),('Final test accuracy (%)','Actual updates / interval')):
        ax.errorbar(thresholds,[a[key+'_mean'] for a in aggregate],yerr=[a[key+'_sd'] for a in aggregate],marker='o',capsize=4)
        ax.set(xlabel='Firing threshold',ylabel=label,xticks=thresholds);ax.grid(alpha=.2)
    for threshold in thresholds:
        means=[statistics.mean(r['validation_percent'] for r in curves if r['threshold']==threshold and r['step']==s) for s in range(500,3001,500)]
        axes[2].plot(range(500,3001,500),means,marker='o',label=str(threshold))
    axes[2].set(xlabel='Training intervals',ylabel='Validation accuracy (%)');axes[2].grid(alpha=.2);axes[2].legend(title='Threshold')
    fig.suptitle('E17a · K=128 · k=32 · b=128 · 3 seeds (threshold 8 reused)')
    fig.savefig(root/'comparison.png',dpi=160);fig.savefig(root/'comparison.svg');plt.close(fig)


def run(root,data):
    root.mkdir(parents=True,exist_ok=False);sources=root/'sources';sources.mkdir()
    oldman=json.loads((OLD/'manifest.json').read_text())
    for n,h in oldman['sources'].items():
        assert base.sha(OLD/'sources'/n)==h;shutil.copy2(OLD/'sources'/n,sources/n)
    for n in ('run_e17a_threshold_grid.py','E17A_THRESHOLD_GRID_PROTOCOL.md'):shutil.copy2(HERE/n,sources/n)
    shutil.copy2(HERE/'E17A_THRESHOLD_GRID_PROTOCOL.md',root/'PROTOCOL.md')
    controls={}
    for seed in range(3):
        for n in ('endpoint-3000.json','summary.json','metrics.csv','firing.csv','config.json','candidate_losses.npy','selected_indices.npy','model-step3000.pt'):
            p=OLD/'runs'/f'K128-k32-seed{seed}'/n;controls[str(p.relative_to(OLD))]=base.sha(p)
    base.initialize()
    man=dict(sources={p.name:base.sha(p) for p in sources.iterdir() if p.is_file()},data={p.name:base.sha(p) for p in (data/'MNIST/raw').glob('*-ubyte')},
        control_artifacts=controls,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        thresholds=list(THRESHOLDS),K=128,k=32,b=128,steps=3000,seeds=[0,1,2],workers=6,cpu_threads=1)
    assert man['data']==oldman['data'];base.dump(root/'manifest.json',man)
    cmd=[sys.executable,str(sources/'run_e17a_threshold_grid.py')];env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    subprocess.run(cmd+['preflight','--root',str(root),'--data',str(data)],check=True,env=env)
    for threshold in THRESHOLDS:
        sub=root/f'threshold-{threshold}';sub.mkdir()
        shutil.copy2(root/'preflight.json',sub/'preflight.json')
        base.dump(sub/'manifest.json',dict(parent_manifest_sha256=base.sha(root/'manifest.json'),threshold=threshold,source_directory='../sources'))
    lock=threading.Lock();done=[];active={};events=[]
    def status():base.dump(root/'status.json',dict(complete=False,training_complete=False,completed=len(done),expected=12,active=active))
    def job(condition):
        threshold,seed=condition;name=f'threshold{threshold}-seed{seed}'
        command=cmd+['worker','--root',str(root),'--data',str(data),'--threshold',str(threshold),'--seed',str(seed)]
        base.dump(root/'commands'/f'{name}.json',command)
        with (root/f'{name}.log').open('w') as log:
            p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            with lock:
                active[name]=dict(threshold=threshold,seed=seed,pid=p.pid);events.append(dict(name=name,pid=p.pid,start=time.time()));status()
            code=p.wait()
        with lock:
            events.append(dict(name=name,returncode=code,end=time.time()));base.dump(root/'runtime_workers.json',dict(workers=6,events=events))
            if code:base.dump(root/'failure.json',dict(run=name,returncode=code));raise RuntimeError(f'{name}: {code}')
            done.append(name);del active[name];status();print(f'Completed {len(done)}/12: {name}',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(job,[(t,s) for s in range(3) for t in THRESHOLDS]))
    base.dump(root/'status.json',dict(complete=False,training_complete=True,completed=12,expected=12))
    subprocess.run(cmd+['report','--root',str(root),'--data',str(data)],check=True,env=env)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','preflight','worker','report'])
    p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--threshold',type=int,choices=THRESHOLDS,default=10);p.add_argument('--seed',type=int,choices=range(3),default=0)
    a=p.parse_args()
    if a.mode=='run':run(a.root.resolve(),a.data.resolve())
    elif a.mode=='preflight':preflight(a.root,a.data)
    elif a.mode=='worker':worker(a.root,a.data,a.threshold,a.seed)
    else:report(a.root,a.data)
