"""Frozen E17a architecture, b128 and k1/8/16/32; separate experiment outputs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import train
from allocation_engines import private_function
from gpu_evaluation_engines import configure_gpu, schedule
from gpu_graph_optimizations import RecordedEvaluator, capture, compact_epoch
from residual_followup_models import ResidualTDT
from residual_stream import ResidualStreamModel
from run_residual_e17 import config, setup, load_data, evaluate, observe, probes, dump, write_csv, sha
from depth_diagnostics import layer_events

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE/'results/e17a-multifire-b128-20260911-r2'
KS = (1, 8, 16, 32)
STEPS = 12000


class Evaluator128(RecordedEvaluator):
    def __init__(self, model, x, y):
        super().__init__(model, x, y, 'gpu_batched')
        self.indices = torch.arange(128, device='cuda')
        self.candidate_codes = self.codes[:128].expand(128, 128).clone()
        capture(self)
        self.mode = 'gpu_graph'


def settings(seed, k, data):
    a = config(seed, data)
    a.block_size, a.max_fires = 128, k
    return a


def generators(seed):
    return torch.Generator().manual_seed(seed+1), torch.Generator().manual_seed(seed+100000)


def initialize():
    setup()
    configure_gpu()


def preflight(root, data):
    initialize()
    a = settings(0, 1, data)
    (x,y),(vx,vy),_ = load_data(a, torch.device('cpu'))
    historical = json.loads((HERE/'results/residual-stream-a8-e17-20260908/preflight.json').read_text())
    old_manifest = json.loads((HERE/'results/residual-stream-a8-e17-20260908/manifest.json').read_text())
    for name in ('train.py','activation_quantization.py','depth_diagnostics.py','residual_stream.py','run_residual_e17.py'):
        assert sha(HERE/name)==old_manifest['sources'][name]
    for name,value in old_manifest['data_sha256'].items():
        assert sha(data/'MNIST/raw'/name)==value
    rows = []
    for seed in range(3):
        initial = evaluate(ResidualTDT(seed,8,76,'a8'), vx, vy)
        expected = next(r for r in historical['initial_validation'] if r['condition']=='E17a' and r['seed']==seed)
        legacy=ResidualStreamModel(seed)
        equivalent=ResidualTDT(seed,8,76,'a8')
        assert torch.equal(legacy.weights,equivalent.weights)
        assert torch.equal(legacy(vx),equivalent(vx))
        assert initial==evaluate(legacy,vx,vy)
        for k in KS:
            a = settings(seed,k,data)
            m = ResidualTDT(seed,8,76,'a8')
            ev = Evaluator128(m,x,y)
            g,bg = generators(seed)
            s = .02
            started = time.perf_counter()
            for step in range(3):
                rg = torch.Generator().set_state(g.get_state())
                rbg = torch.Generator().set_state(bg.get_state())
                plan = schedule(m,x,a,rg,rbg)
                result,_ = compact_epoch(m,x,y,a,g,s,bg,ev)
                losses = ev.last_losses.clone()
                assert torch.equal(plan.indices,ev.last_plan.indices)
                assert torch.equal(plan.codes,ev.last_plan.codes)
                assert torch.equal(plan.batches,ev.last_plan.batches)
                ev.mode = 'gpu_batched'
                eager,_ = ev.evaluate(m,plan)
                ev.mode = 'gpu_graph'
                assert torch.equal(losses,eager)
                cursor = 0
                def recorded_loss(model,bx,by,weights=None):
                    nonlocal cursor
                    assert torch.equal(weights[plan.indices],plan.codes[cursor])
                    assert torch.equal(bx,x[plan.batches[cursor//2]])
                    assert torch.equal(by,y[plan.batches[cursor//2]])
                    value = losses[cursor]
                    cursor += 1
                    return value
                reference = private_function(train.epoch,{'loss':recorded_loss})(m,x,y,a,rg,s,rbg)
                assert cursor == 128
                assert torch.equal(result[0],reference[0]) and torch.equal(result[1],reference[1])
                assert result[2] == reference[2] and result[3] == reference[3]
                assert torch.equal(g.get_state(),rg.get_state()) and torch.equal(bg.get_state(),rbg.get_state())
                m.weights.copy_(result[0]);s=result[3]
            rows.append(dict(seed=seed,k=k,initial_validation=initial,verified_intervals=3,
                             historical_initial_validation=expected,legacy_current_cpu_bitwise_equal=True,
                             graph_eager_equal=True,original_epoch_decisions_equal=True,
                             seconds=time.perf_counter()-started))
            del ev
            torch.cuda.empty_cache()
    dump(root/'preflight.json',dict(passed=True,runs=rows,test_evaluated=False))
    print('Preflight passed: 12 conditions/seeds, 36 intervals',flush=True)


def worker(root,data,k,seed):
    initialize()
    a = settings(seed,k,data)
    m = ResidualTDT(seed,8,76,'a8')
    out = root/'runs'/f'b128-k{k}-seed{seed}'
    out.mkdir(parents=True,exist_ok=False)
    cfg = {key:str(v) if isinstance(v,Path) else v for key,v in vars(a).items()}
    cfg.update(architecture='E17a',blocks=8,width=76,num_params=100016,shapes=m.shapes,
               layer_scales=m.scales,activation_precision='a8',hidden_activation='relu',
               engine='gpu_graph_b128_cpu_compact',candidate_device='cuda',evaluation_device='cpu',
               stream_dtype='float32',source_manifest_sha256=sha(root/'manifest.json'))
    dump(out/'config.json',cfg)
    (x,y),(vx,vy),(tx,ty) = load_data(a,m.device)
    g,bg = generators(seed);s=.02
    initial,signals,activations,ratios = observe(m,vx,vy,0)
    expected = next(r for r in json.loads((root/'preflight.json').read_text())['runs'] if r['seed']==seed and r['k']==k)
    assert initial == expected['initial_validation']
    dump(out/'initial_validation.json',initial)
    pr = probes(m,x,y,seed,'initial')
    write_csv(out/'probes.csv',pr)
    ev = Evaluator128(m,x,y)
    losses = np.lib.format.open_memmap(out/'candidate_losses.npy',mode='w+',dtype='float32',shape=(STEPS,128))
    abs_y = np.lib.format.open_memmap(out/'abs_y.npy',mode='w+',dtype='float32',shape=(STEPS,64))
    selected = np.lib.format.open_memmap(out/'selected_indices.npy',mode='w+',dtype='int32',shape=(STEPS,128))
    started = time.perf_counter();total=0;hist={}
    with (out/'metrics.csv').open('w',newline='') as mf, (out/'firing.csv').open('w',newline='') as ff, (out/'layer_metrics.csv').open('w',newline='') as lf:
        mw=lw=None
        fw=csv.DictWriter(ff,fieldnames=['step','action']);fw.writeheader()
        for step in range(1,STEPS+1):
            (proposal,indices,stats,new_s),timing = compact_epoch(m,x,y,a,g,s,bg,ev)
            values=np.asarray(stats.pop('abs_y_values'),dtype=np.float32)
            losses[step-1]=ev.last_losses.numpy();abs_y[step-1]=values;selected[step-1]=indices.numpy()
            changed=(proposal!=m.weights).nonzero().flatten()
            assert len(changed)==stats['fires'] and len(changed)<=k
            assert bool(torch.all((proposal[changed].int()-m.weights[changed].int()).abs()==1))
            fw.writerow(dict(step=step,action=';'.join(f'{int(i)}:{int(proposal[i])}' for i in changed)))
            for event in layer_events(m,proposal,indices):
                row=dict(step=step,**event)
                if lw is None:lw=csv.DictWriter(lf,fieldnames=list(row));lw.writeheader()
                lw.writerow(row)
            for key,value in stats.pop('counter_histogram').items():hist[key]=hist.get(key,0)+value
            total+=len(changed);m.weights.copy_(proposal);s=new_s
            row=dict(step=step,elapsed_seconds=time.perf_counter()-started,
                     train_candidate_forward_equivalents=step*128,total_fires=total,
                     abs_y_mean=float(values.astype('float64').mean()),val_loss=None,val_accuracy=None,**timing,**stats)
            if step%500==0:
                final,sr,ar,rr=observe(m,vx,vy,step)
                signals.extend(sr);activations.extend(ar);ratios.extend(rr)
                row.update(val_loss=final['loss'],val_accuracy=final['accuracy'])
                for name,records in [('signal',signals),('activation',activations),('rms_ratios',ratios)]:write_csv(out/f'{name}.csv',records)
                torch.save(dict(weights=m.weights,step=step,scale=s,generator=g.get_state(),batch_generator=bg.get_state(),config=cfg),out/'checkpoint.pt')
                losses.flush();abs_y.flush();selected.flush()
                dump(out/'progress.json',dict(step=step,validation=final,total_fires=total,elapsed_seconds=time.perf_counter()-started))
                print(f'k={k} seed={seed} step={step} val={final["accuracy"]:.3%} mean_fires={total/step:.3f}',flush=True)
            if mw is None:mw=csv.DictWriter(mf,fieldnames=list(row));mw.writeheader()
            mw.writerow(row);mf.flush();ff.flush();lf.flush()
    losses.flush();abs_y.flush();selected.flush()
    elapsed=time.perf_counter()-started
    pr.extend(probes(m,x,y,seed,'final'));write_csv(out/'probes.csv',pr)
    torch.save(dict(weights=m.weights,scale=s,config=cfg),out/'model.pt')
    test=evaluate(m,tx,ty)
    dump(out/'summary.json',dict(k=k,b=128,seed=seed,steps=STEPS,status='success',initial_validation=initial,
         final_validation=final,test=test,test_evaluations=1,total_fires=total,
         train_candidate_forward_equivalents=STEPS*128,elapsed_seconds=elapsed,counter_histogram=hist))
    print(f'COMPLETE k={k} seed={seed}; final test saved',flush=True)


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def report(root):
    setup()
    rows=[];intervals=[];distributions=[];curves=[]
    for k in KS:
        for seed in range(3):
            out=root/'runs'/f'b128-k{k}-seed{seed}'
            summary=json.loads((out/'summary.json').read_text())
            cfg=json.loads((out/'config.json').read_text())
            assert cfg['block_size']==128 and cfg['max_fires']==k and cfg['steps']==STEPS
            assert summary['test_evaluations']==1 and summary['train_candidate_forward_equivalents']==STEPS*128
            metrics=read_csv(out/'metrics.csv');actions=read_csv(out/'firing.csv')
            assert len(metrics)==len(actions)==STEPS
            loss=np.load(out/'candidate_losses.npy',mmap_mode='r');ys=np.load(out/'abs_y.npy',mmap_mode='r');indices=np.load(out/'selected_indices.npy',mmap_mode='r')
            assert loss.shape==(STEPS,128) and ys.shape==(STEPS,64) and indices.shape==(STEPS,128)
            assert np.isfinite(loss).all() and np.array_equal(abs(loss[:,::2]-loss[:,1::2]),ys)
            weights=ResidualTDT(seed,8,76,'a8').weights.clone();scale=.02;total=0;fires=[]
            for step,(r,act) in enumerate(zip(metrics,actions),1):
                assert int(r['step'])==int(act['step'])==step
                assert int(r['train_candidate_forward_equivalents'])==step*128
                assert float(r['scale'])==scale
                scale=max(1e-5,.9*scale+.1*float(np.sort(ys[step-1])[32]))
                changes=[] if not act['action'] else [tuple(map(int,p.split(':'))) for p in act['action'].split(';')]
                assert len(set(i for i,v in changes))==len(changes)==int(r['fires'])<=k
                active=set(map(int,indices[step-1]));assert len(active)==128
                for i,v in changes:
                    assert i in active and v in (-1,0,1) and abs(int(weights[i])-v)==1
                    weights[i]=v
                f=len(changes);total+=f;fires.append(f)
                assert total==int(r['total_fires'])
                intervals.append(dict(k=k,b=128,seed=seed,step=step,fires=f,total_fires=total))
                if r['val_accuracy']:curves.append(dict(k=k,seed=seed,step=step,validation_percent=100*float(r['val_accuracy']),validation_loss=float(r['val_loss'])))
            saved=torch.load(out/'model.pt',map_location='cpu',weights_only=False)
            assert saved['weights'].dtype==torch.int8 and saved['weights'].numel()==100016
            assert torch.equal(weights,saved['weights']) and saved['scale']==scale and total==summary['total_fires']
            assert sum(int(r['fires']) for r in read_csv(out/'layer_metrics.csv'))==total
            for f in range(k+1):distributions.append(dict(k=k,seed=seed,fires=f,intervals=fires.count(f)))
            rows.append(dict(k=k,b=128,seed=seed,test_percent=100*summary['test']['accuracy'],
                 validation_percent=100*summary['final_validation']['accuracy'],validation_loss=summary['final_validation']['loss'],
                 mean_fires=statistics.mean(fires),total_fires=total,cap_percent=100*fires.count(k)/STEPS,
                 max_fires=max(fires),elapsed_seconds=summary['elapsed_seconds']))
    ag=[];paired=[]
    for k in KS:
        subset=[r for r in rows if r['k']==k];a=dict(k=k,b=128)
        for key in ('test_percent','validation_percent','validation_loss','mean_fires','total_fires','cap_percent','elapsed_seconds'):
            a[key+'_mean']=statistics.mean(r[key] for r in subset)
            a[key+'_sd']=statistics.stdev(r[key] for r in subset)
        delta=[r['test_percent']-next(t['test_percent'] for t in rows if t['k']==1 and t['seed']==r['seed']) for r in subset]
        effect=dict(k=k,mean_delta_pp=statistics.mean(delta),sd_delta_pp=statistics.stdev(delta),
                    seed0_pp=delta[0],seed1_pp=delta[1],seed2_pp=delta[2],all_seeds_improve=all(d>0 for d in delta))
        paired.append(effect);ag.append(a)
    for name,records in [('per_seed',rows),('aggregate',ag),('paired_effects',paired),('interval_fires',intervals),('firing_distribution',distributions),('learning_curves',curves)]:write_csv(root/f'{name}.csv',records)
    text=['# E17a b128 同時発火比較','', '8残差ブロック・幅76・100,016三値重み・A8/ReLU。各条件3 seed、12,000区間。±は標本SD。', '',
          '| k | test % | k1との差 pt | 平均発火数/区間 | 上限到達率 % |', '|---:|---:|---:|---:|---:|']
    for a,e in zip(ag,paired):text.append(f'| {a["k"]} | {a["test_percent_mean"]:.3f} ± {a["test_percent_sd"]:.3f} | {e["mean_delta_pp"]:+.3f} ± {e["sd_delta_pp"]:.3f} | {a["mean_fires_mean"]:.3f} | {a["cap_percent_mean"]:.3f} |')
    text+=['','全条件b128の新規学習。同一seedのk1に対する改善の一致: '+', '.join(f'k{e["k"]}={e["all_seeds_improve"]}' for e in paired[1:])+'。',
           '', '全12 run・144,000区間、18,432,000学習forward相当。各run最終test1回、最良モデル選択なし。GPU Graph/FP32 IEEEとCPU compact判断を全条件で共通使用。CPU歴史的E17a（b16）との純粋なk効果の比較ではない。',
           '', '監査: 全区間の候補差、S更新、連番、forward数、上限、合法遷移、行列発火総数、最終重み再構成とINT8三値制約を確認。事前試験で36区間のGraph/eager候補損失と元epoch判断が一致。全学習候補の独立forward再実行およびtest再評価はしない。',
           '', '3 seedの記述的比較。実更新数・時間・FLOPsは同一ではなく、統計的有意差、最適k、総コスト優位、集合更新の期待降下は証明しない。',
           '', '詳細: per_seed.csv、aggregate.csv、paired_effects.csv、interval_fires.csv、firing_distribution.csv、learning_curves.csv、runs/。']
    (root/'README.md').write_text('\n'.join(text)+'\n')
    dump(root/'audit.json',dict(passed=True,runs=12,intervals=144000,test_reevaluated=False,
                              full_candidate_forward_recomputed=False,final_weights_reconstructed=True))
    dump(root/'status.json',dict(complete=True,training_complete=True,completed=12,expected=12))
    dump(root/'artifacts_sha256.json',{str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifacts_sha256.json'})
    print('\n'.join(text),flush=True)


def run(root,data):
    root.mkdir(parents=True,exist_ok=False)
    sources=root/'sources';sources.mkdir()
    names=['run_e17a_multifire.py','E17A_MULTIFIRE_PROTOCOL.md','train.py','activation_quantization.py',
           'depth_diagnostics.py','residual_stream.py','residual_followup_models.py','run_residual_e17.py',
           'allocation_engines.py','gpu_evaluation_engines.py','gpu_graph_optimizations.py']
    for name in names:shutil.copy2(HERE/name,sources/name)
    shutil.copy2(HERE/'E17A_MULTIFIRE_PROTOCOL.md',root/'PROTOCOL.md')
    initialize()
    dump(root/'manifest.json',dict(sources={n:sha(sources/n) for n in names},
         data={p.name:sha(p) for p in (data/'MNIST/raw').glob('*-ubyte')},
         python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(0),nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),
         git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),
         ks=list(KS),b=128,seeds=[0,1,2],steps=STEPS,cpu_threads=1,gpu_workers=1))
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    command=[sys.executable,str(sources/'run_e17a_multifire.py')]
    subprocess.run(command+['preflight','--root',str(root),'--data',str(data)],check=True,env=env)
    completed=0
    for seed in range(3):
        # Rotate condition order; independent initializations throughout.
        order=list(KS)[seed:]+list(KS)[:seed]
        for k in order:
            dump(root/'status.json',dict(complete=False,training_complete=False,completed=completed,expected=12,active_k=k,active_seed=seed))
            cmd=command+['worker','--root',str(root),'--data',str(data),'--k',str(k),'--seed',str(seed)]
            dump(root/'commands'/f'k{k}-seed{seed}.json',cmd)
            with (root/f'k{k}-seed{seed}.log').open('w') as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            if result.returncode:
                dump(root/'status.json',dict(complete=False,completed=completed,expected=12,failed_k=k,failed_seed=seed,returncode=result.returncode))
                raise RuntimeError(f'Failed k{k} seed{seed}; see preserved log')
            completed+=1;print(f'Completed {completed}/12: k{k} seed{seed}',flush=True)
    dump(root/'status.json',dict(complete=False,training_complete=True,completed=12,expected=12))
    subprocess.run(command+['report','--root',str(root),'--data',str(data)],check=True,env=env)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','preflight','worker','report'])
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT);p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--k',type=int,choices=KS,default=1);p.add_argument('--seed',type=int,choices=range(3),default=0)
    args=p.parse_args()
    # Source snapshots use the explicitly supplied root/data and repository references.
    if HERE.name=='sources':HERE=Path(__file__).resolve().parents[3]
    if args.mode=='run':run(args.root.resolve(),args.data.resolve())
    elif args.mode=='preflight':preflight(args.root,args.data)
    elif args.mode=='worker':worker(args.root,args.data,args.k,args.seed)
    else:report(args.root)
