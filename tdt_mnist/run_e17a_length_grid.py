"""Length-only follow-up using the immutable preceding E17a multifire worker."""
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
import run_e17a_multifire as base

HERE=Path(__file__).resolve().parent
if HERE.name=='sources':HERE=Path(__file__).resolve().parents[3]
OLD=HERE/'results/e17a-multifire-b128-20260911-r2'
DEFAULT=HERE/'results/e17a-multifire-length-grid-20260911'
LENGTHS=(1000,3000,6000)
KS=(1,8,16,32)
base.HERE=HERE
original_settings=base.settings


def configure_length(steps):
    base.STEPS=steps
    def settings(seed,k,data):
        a=original_settings(seed,k,data)
        a.steps=steps
        return a
    base.settings=settings


def preflight(root,data):
    for steps in LENGTHS:
        configure_length(steps)
        for seed in range(3):
            for k in KS:
                old=vars(original_settings(seed,k,data));new=vars(base.settings(seed,k,data))
                assert {key for key in old if old[key]!=new[key]}=={'steps'}
                assert new['steps']==steps
    configure_length(12000)
    base.preflight(root,data)
    previous=json.loads((OLD/'preflight.json').read_text())
    current=json.loads((root/'preflight.json').read_text())
    for r in current['runs']:
        p=next(v for v in previous['runs'] if (v['k'],v['seed'])==(r['k'],r['seed']))
        assert p['initial_validation']==r['initial_validation']
    base.dump(root/'length_config_audit.json',dict(passed=True,only_changed_setting='steps',lengths=list(LENGTHS),previous_initial_validation_equal=True))


def worker(root,data,steps,k,seed):
    configure_length(steps)
    base.worker(root/f'length-{steps}',data,k,seed)


def audit_run(root,data,steps,k,seed,vx,vy):
    out=root/f'length-{steps}'/'runs'/f'b128-k{k}-seed{seed}'
    prior=OLD/'runs'/f'b128-k{k}-seed{seed}'
    s=json.loads((out/'summary.json').read_text());cfg=json.loads((out/'config.json').read_text())
    assert s['steps']==cfg['steps']==steps and s['test_evaluations']==1
    assert s['k']==cfg['max_fires']==k and s['b']==cfg['block_size']==128
    assert s['train_candidate_forward_equivalents']==steps*128
    metrics=base.read_csv(out/'metrics.csv');actions=base.read_csv(out/'firing.csv')
    assert len(metrics)==len(actions)==steps
    loss=np.load(out/'candidate_losses.npy',mmap_mode='r');ys=np.load(out/'abs_y.npy',mmap_mode='r');idx=np.load(out/'selected_indices.npy',mmap_mode='r')
    assert loss.shape==(steps,128) and ys.shape==(steps,64) and idx.shape==(steps,128)
    assert np.isfinite(loss).all() and np.array_equal(abs(loss[:,::2]-loss[:,1::2]),ys)
    model=base.ResidualTDT(seed,8,76,'a8');weights=model.weights.clone();scale=.02;total=0;fires=[];intervals=[];curves=[]
    for step,(r,act) in enumerate(zip(metrics,actions),1):
        assert int(r['step'])==int(act['step'])==step and int(r['train_candidate_forward_equivalents'])==step*128
        assert float(r['scale'])==scale
        scale=max(1e-5,.9*scale+.1*float(np.sort(ys[step-1])[32]))
        changes=[] if not act['action'] else [tuple(map(int,p.split(':'))) for p in act['action'].split(';')]
        active=set(map(int,idx[step-1]));assert len(active)==128
        assert len(set(i for i,v in changes))==len(changes)==int(r['fires'])<=k
        for i,v in changes:
            assert i in active and v in (-1,0,1) and abs(int(weights[i])-v)==1
            weights[i]=v
        f=len(changes);fires.append(f);total+=f
        assert total==int(r['total_fires'])
        intervals.append(dict(length=steps,k=k,seed=seed,step=step,fires=f,total_fires=total))
        if r['val_accuracy']:curves.append(dict(length=steps,k=k,seed=seed,step=step,validation_percent=100*float(r['val_accuracy']),validation_loss=float(r['val_loss'])))
    assert [int(r['step']) for r in metrics if r['val_accuracy']]==list(range(500,steps+1,500))
    saved=torch.load(out/'model.pt',map_location='cpu',weights_only=False)
    cp=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
    assert saved['weights'].dtype==torch.int8 and saved['weights'].numel()==100016
    assert torch.equal(weights,saved['weights']) and saved['scale']==scale and total==s['total_fires']
    assert cp['step']==steps and torch.equal(cp['weights'],weights) and cp['scale']==scale
    assert sum(int(r['fires']) for r in base.read_csv(out/'layer_metrics.csv'))==total
    model.weights.copy_(weights);assert base.evaluate(model,vx,vy)==s['final_validation']
    oldmetrics=base.read_csv(prior/'metrics.csv')[:steps]
    oldactions=base.read_csv(prior/'firing.csv')[:steps]
    prefix=dict(length=steps,k=k,seed=seed,
        candidate_losses_equal=bool(np.array_equal(loss,np.load(prior/'candidate_losses.npy',mmap_mode='r')[:steps])),
        selected_indices_equal=bool(np.array_equal(idx,np.load(prior/'selected_indices.npy',mmap_mode='r')[:steps])),
        firing_equal=actions==oldactions,
        scale_equal=all(r['scale']==p['scale'] for r,p in zip(metrics,oldmetrics)))
    prefix['all_equal']=all(prefix[key] for key in ('candidate_losses_equal','selected_indices_equal','firing_equal','scale_equal'))
    row=dict(length=steps,k=k,b=128,seed=seed,source='new_training',test_percent=s['test']['accuracy']*100,
         validation_percent=s['final_validation']['accuracy']*100,validation_loss=s['final_validation']['loss'],
         mean_fires=statistics.mean(fires),total_fires=total,cap_percent=100*fires.count(k)/steps,max_fires=max(fires),elapsed_seconds=s['elapsed_seconds'])
    return row,intervals,curves,prefix


def report(root,data):
    base.setup()
    status=json.loads((root/'status.json').read_text());assert status['training_complete'] and status['completed']==36
    manifest=json.loads((root/'manifest.json').read_text())
    for n,h in manifest['sources'].items():assert base.sha(root/'sources'/n)==h
    for n,h in manifest['data'].items():assert base.sha(data/'MNIST/raw'/n)==h
    assert base.sha(OLD/'per_seed.csv')==manifest['previous_per_seed_sha256']
    _,(vx,vy),_=base.load_data(original_settings(0,1,data),torch.device('cpu'))
    rows=[];intervals=[];curves=[];prefix=[]
    for steps in LENGTHS:
        for k in KS:
            for seed in range(3):
                r,i,c,p=audit_run(root,data,steps,k,seed,vx,vy)
                rows.append(r);intervals.extend(i);curves.extend(c);prefix.append(p)
    oldrows=[]
    for r in base.read_csv(OLD/'per_seed.csv'):
        oldrows.append(dict(length=12000,k=int(r['k']),b=128,seed=int(r['seed']),source='historical_12000',
            **{key:float(r[key]) for key in ('test_percent','validation_percent','validation_loss','mean_fires','total_fires','cap_percent','max_fires','elapsed_seconds')}))
    combined=rows+oldrows;aggregate=[];effects=[];length_effects=[]
    for length in (*LENGTHS,12000):
        for k in KS:
            selected=[r for r in combined if r['length']==length and r['k']==k]
            agg=dict(length=length,k=k,source=selected[0]['source'])
            for key in ('test_percent','validation_percent','validation_loss','mean_fires','total_fires','cap_percent'):
                agg[key+'_mean']=statistics.mean(r[key] for r in selected);agg[key+'_sd']=statistics.stdev(r[key] for r in selected)
            aggregate.append(agg)
            delta=[r['test_percent']-next(p['test_percent'] for p in combined if p['length']==length and p['k']==1 and p['seed']==r['seed']) for r in selected]
            effects.append(dict(length=length,k=k,mean_delta_pp=statistics.mean(delta),sd_delta_pp=statistics.stdev(delta),seed0_pp=delta[0],seed1_pp=delta[1],seed2_pp=delta[2],all_seeds_improve=all(d>0 for d in delta)))
            if length!=12000:
                delta=[r['test_percent']-next(p['test_percent'] for p in oldrows if p['k']==k and p['seed']==r['seed']) for r in selected]
                length_effects.append(dict(length=length,k=k,mean_delta_vs_12000_pp=statistics.mean(delta),sd_delta_pp=statistics.stdev(delta),seed0_pp=delta[0],seed1_pp=delta[1],seed2_pp=delta[2]))
    for name,records in [('per_seed',rows),('combined_per_seed',combined),('aggregate',aggregate),('paired_effects',effects),('length_effects_vs_12000',length_effects),('interval_fires',intervals),('learning_curves',curves),('prefix_audit',prefix)]:base.write_csv(root/f'{name}.csv',records)
    lines=['# E17a b128 同時発火・学習長比較','', '新規36 run: 区間数1,000/3,000/6,000 × k1/8/16/32 × seed0/1/2。E17a構造・b128・その他学習条件を継承。±は3 seedの標本SD。12,000区間は前回保存結果。', '', '| 区間数 | k1 test % | k8 test % | k16 test % | k32 test % |','|---:|---:|---:|---:|---:|']
    for length in (*LENGTHS,12000):
        vals=[next(a for a in aggregate if a['length']==length and a['k']==k) for k in KS]
        lines.append('| '+str(length)+('（既存）' if length==12000 else '')+' | '+' | '.join(f'{a["test_percent_mean"]:.3f} ± {a["test_percent_sd"]:.3f}' for a in vals)+' |')
    lines+=['', '| 区間数 | k | k1との差 pt | 全3 seed改善 | 平均実発火数/区間 | 上限到達率 % |', '|---:|---:|---:|---|---:|---:|']
    for length in LENGTHS:
        for k in KS:
            a=next(a for a in aggregate if a['length']==length and a['k']==k);e=next(e for e in effects if e['length']==length and e['k']==k)
            lines.append(f'| {length} | {k} | {e["mean_delta_pp"]:+.3f} ± {e["sd_delta_pp"]:.3f} | {e["all_seeds_improve"] if k!=1 else "対照"} | {a["mean_fires_mean"]:.3f} | {a["cap_percent_mean"]:.3f} |')
    all_prefix=all(p['all_equal'] for p in prefix)
    lines+=['','全36 runを初期状態から新規学習。新規120,000区間・15,360,000学習forward相当。各runは指定最終時点のtest1回のみ。学習長の異なる同一k/seedは共通系列を持つので、独立seedとして数えない。',
        '',f'保存記録監査: 全36 runの候補差・S更新・発火上限・合法遷移・最終重み再構成・checkpoint・validation再現と、凍結ソース/データハッシュを確認。前回12,000区間の対応する前半と候補損失・座標・発火・Sが全て一致: {all_prefix}。test再評価、全候補forwardの独立再実行なし。',
        '', '同じ学習長内では候補forward数を一致させたが、実発火数・実時間・総FLOPsは一致しない。GPU/CPU共有資源下の時間は公平な速度比較ではない。3 seedの記述的比較であり、最適kや統計的有意差の証明ではない。',
        '', '詳細: aggregate.csv、per_seed.csv、paired_effects.csv、length_effects_vs_12000.csv、interval_fires.csv、learning_curves.csv、prefix_audit.csv。図: comparison.png / comparison.svg。']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    base.dump(root/'audit.json',dict(passed=True,runs=36,intervals=120000,forward_equivalents=15360000,
         previous_prefix_all_equal=all_prefix,saved_validation_all_equal=True,final_weights_reconstructed=True,
         source_data_hashes_equal=True,test_reevaluated=False,full_forward_recomputed=False))
    plot(root,aggregate)
    base.dump(root/'status.json',dict(complete=True,training_complete=True,completed=36,expected=36))
    base.dump(root/'artifacts_sha256.json',{str(p.relative_to(root)):base.sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifacts_sha256.json'})
    print('\n'.join(lines),flush=True)


def plot(root,aggregate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    lengths=[1000,3000,6000,12000]
    for k,color in zip(KS,('#556575','#14866d','#3276bb','#b36724')):
        rs=[next(a for a in aggregate if a['length']==n and a['k']==k) for n in lengths]
        for ax,key,label in zip(axes,('test_percent','validation_loss','mean_fires'),('Final test accuracy (%)','Final validation loss','Mean actual updates / interval')):
            ax.errorbar(lengths,[r[key+'_mean'] for r in rs],yerr=[r[key+'_sd'] for r in rs],color=color,label=f'k={k}',marker='o',capsize=3)
            ax.set(xlabel='Training intervals',ylabel=label,xticks=lengths)
            ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle('E17a · b=128 · 3 seeds · mean ± sample SD (12,000: previous experiment)')
    fig.savefig(root/'comparison.png',dpi=160);fig.savefig(root/'comparison.svg');plt.close(fig)


def run(root,data):
    root.mkdir(parents=True,exist_ok=False);sources=root/'sources';sources.mkdir()
    oldmanifest=json.loads((OLD/'manifest.json').read_text())
    for name,h in oldmanifest['sources'].items():
        assert base.sha(OLD/'sources'/name)==h
        shutil.copy2(OLD/'sources'/name,sources/name)
    for name in ('run_e17a_length_grid.py','E17A_LENGTH_GRID_PROTOCOL.md'):shutil.copy2(HERE/name,sources/name)
    shutil.copy2(HERE/'E17A_LENGTH_GRID_PROTOCOL.md',root/'PROTOCOL.md')
    base.initialize()
    manifest=dict(sources={p.name:base.sha(p) for p in sources.iterdir() if p.is_file()},
        data={p.name:base.sha(p) for p in (data/'MNIST/raw').glob('*-ubyte')},previous_per_seed_sha256=base.sha(OLD/'per_seed.csv'),
        python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        lengths=list(LENGTHS),ks=list(KS),b=128,seeds=[0,1,2],workers=6,cpu_threads=1,
        git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip())
    assert manifest['data']==oldmanifest['data']
    base.dump(root/'manifest.json',manifest)
    command=[sys.executable,str(sources/'run_e17a_length_grid.py')]
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    subprocess.run(command+['preflight','--root',str(root),'--data',str(data)],check=True,env=env)
    for steps in LENGTHS:
        sub=root/f'length-{steps}';sub.mkdir()
        shutil.copy2(root/'preflight.json',sub/'preflight.json')
        base.dump(sub/'manifest.json',dict(parent_manifest_sha256=base.sha(root/'manifest.json'),steps=steps,source_directory='../sources'))
    lock=threading.Lock();completed=[];active={};events=[]
    def status():base.dump(root/'status.json',dict(complete=False,training_complete=False,completed=len(completed),expected=36,active=active))
    def job(condition):
        steps,k,seed=condition;name=f'n{steps}-k{k}-seed{seed}'
        cmd=command+['worker','--root',str(root),'--data',str(data),'--steps',str(steps),'--k',str(k),'--seed',str(seed)]
        base.dump(root/'commands'/f'{name}.json',cmd)
        with (root/f'{name}.log').open('w') as log:
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            with lock:
                active[name]=dict(steps=steps,k=k,seed=seed,pid=p.pid);events.append(dict(name=name,pid=p.pid,start=time.time()));status()
            code=p.wait()
        with lock:
            events.append(dict(name=name,returncode=code,end=time.time()));base.dump(root/'runtime_workers.json',dict(workers=6,events=events))
            if code:base.dump(root/'failure.json',dict(condition=name,returncode=code));raise RuntimeError(f'{name} failed: {code}')
            completed.append(name);del active[name];status();print(f'Completed {len(completed)}/36: {name}',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(job,[(n,k,s) for n in LENGTHS for s in range(3) for k in KS]))
    base.dump(root/'status.json',dict(complete=False,training_complete=True,completed=36,expected=36))
    subprocess.run(command+['report','--root',str(root),'--data',str(data)],check=True,env=env)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','preflight','worker','report'])
    p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--steps',type=int,choices=LENGTHS,default=1000);p.add_argument('--k',type=int,choices=KS,default=1);p.add_argument('--seed',type=int,choices=range(3),default=0)
    a=p.parse_args()
    if a.mode=='run':run(a.root.resolve(),a.data.resolve())
    elif a.mode=='preflight':preflight(a.root,a.data)
    elif a.mode=='worker':worker(a.root,a.data,a.steps,a.k,a.seed)
    else:report(a.root,a.data)
