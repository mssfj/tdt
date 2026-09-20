"""E37a: fixed E35 candidates, nested train guards. No training/test."""
import json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,OFF,SHAPES,setup,datasets,matrices,forward,dump
OLD=HERE/'results/e35-e36-v60-20260920'
ROOT=HERE/'results/e37a-v60-20260920'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    for p in [Path(__file__),HERE/'E37_GUARD_PROTOCOL.md',HERE/'experiment_v59.py',HERE/'activation_quantization.py',HERE/'residual_followup_models.py']:
        dest=ROOT/'sources'/p.name;dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:dest.write_bytes(p.read_bytes())
    setup();data=datasets();tx,ty=data[0]
    source_rows=[(p,json.loads(p.read_text())) for p in sorted((OLD/'diagnostics').glob('best-*.json'))]
    assert len(source_rows)==192
    dump(ROOT/'manifest.json',dict(units=192,seeds=[0,1,2],guard_batches=[128,512,1024],policies=['all-k8','output-k1','all-k1'],torch=torch.__version__,gpu=torch.cuda.get_device_name(),source_summary_sha256=sha(OLD/'summary.json'),test_evaluations=0))
    records=[];started=time.perf_counter()
    for seed in range(3):
        p=HERE/f'results/e31-e34-v60-20260916/runs/E34-output-s{seed}/best.pt'
        ck=torch.load(p,map_location='cpu',weights_only=False);c,s=ck['codes'].cuda(),ck['scales'].cuda();before=c.clone();m=matrices(c,s)
        for path,old in source_rows:
            if old['seed']!=seed:continue
            out=ROOT/'diagnostics'/path.name
            if out.exists():records.append(json.loads(out.read_text()));continue
            assert sha(p)==old['source_sha256']
            layer,repeat=old['layer'],old['repeat'];rng=np.random.default_rng(650000+seed*10000+1000+layer*10+repeat)
            ids=rng.choice(len(tx),256,replace=False)
            extra_rng=np.random.default_rng(670000+seed*10000+layer*10+repeat)
            available=np.setdiff1d(np.arange(len(tx)),ids)
            guard_ids=np.concatenate([ids[128:],extra_rng.choice(available,896,replace=False)])
            assert len(np.unique(guard_ids))==1024 and not np.isin(guard_ids,ids[:128]).any()
            base=c[OFF[layer]:OFF[layer+1]].view(SHAPES[layer]).float();work=[m]
            for k in [1,8]:
                d=torch.zeros_like(base).flatten();d[old['indices'][:k]]=torch.tensor(old['changes'][:k],device='cuda')
                d=d.view_as(base);assert bool(((base+d).abs()<=1).all())
                mm=m.copy();mm[layer]=(base+d)*s[layer];work.append(mm)
            torch.cuda.synchronize();start=time.perf_counter();losses=[[],[],[]];times=[]
            for offset in range(0,1024,128):
                ix=guard_ids[offset:offset+128]
                for j,mm in enumerate(work):losses[j].append(F.cross_entropy(forward(tx[ix],mm,.5),ty[ix],reduction='none'))
                torch.cuda.synchronize();times.append(time.perf_counter()-start)
            losses=[torch.cat(v) for v in losses]
            comparisons=[]
            for j,k in enumerate([1,8],1):
                diagnostic=old[f'k{k}_delta'][2]
                for b in [128,512,1024]:
                    delta=float((losses[j][:b]-losses[0][:b]).mean())
                    if b==128:assert abs(delta-old[f'k{k}_delta'][1])<1e-6
                    comparisons.append(dict(k=k,batch=b,guard_delta=delta,accepted=delta<0,diagnostic_delta=diagnostic,guarded_diagnostic_delta=diagnostic if delta<0 else 0.,guard_layer_examples=2*b*16,total_selection_layer_examples=old['proposal_layer_examples']+2*b*16,baseline128_acceptance_disagreement=(delta<0)!=(old[f'k{k}_delta'][1]<0) if b==128 else None))
            row=dict(id=old['id'],seed=seed,layer=layer,repeat=repeat,source_sha256=sha(path),checkpoint_sha256=sha(p),guard_indices=guard_ids.tolist(),proposal_indices=ids[:128].tolist(),combined_runtime_seconds=times[-1],combined_prefix_seconds={str(b):times[b//128-1] for b in [128,512,1024]},comparisons=comparisons,test_evaluations=0)
            dump(out,row);records.append(row)
        assert torch.equal(c,before)
        print('COMPLETE seed',seed,flush=True)
    summary=[]
    for seed in range(3):
      for group,layers in [('all',range(16)),('hidden',range(15)),('output',[15])]:
       units=[r for r in records if r['seed']==seed and r['layer'] in layers]
       for policy in ['all-k8','output-k1','all-k1']:
        for b in [128,512,1024]:
            chosen=[]
            for r in units:
                k=1 if policy=='all-k1' or (policy=='output-k1' and r['layer']==15) else 8
                chosen.append(next(v for v in r['comparisons'] if v['batch']==b and v['k']==k))
            accepted=[v for v in chosen if v['accepted']];deltas=[v['guarded_diagnostic_delta'] for v in chosen];cost=sum(v['total_selection_layer_examples'] for v in chosen)
            summary.append(dict(seed=seed,layer_group=group,policy=policy,batch=b,units=len(units),mean_guarded_diagnostic_delta=float(np.mean(deltas)),acceptance=len(accepted)/len(chosen),false_improvement=sum(v['diagnostic_delta']>=0 for v in accepted)/len(accepted) if accepted else None,harmful_component=float(np.mean([max(0,d) for d in deltas])),beneficial_component=float(np.mean([min(0,d) for d in deltas])),total_selection_layer_examples=cost,improvement_per_million_layer_examples=-sum(deltas)/cost*1e6))
    dump(ROOT/'summary.json',dict(groups=summary,units=len(records),comparisons=sum(len(r['comparisons']) for r in records),elapsed_seconds=time.perf_counter()-started,baseline128_acceptance_disagreements=sum(v['baseline128_acceptance_disagreement'] is True for r in records for v in r['comparisons']),test_evaluations=0))
    dump(ROOT/'FINISHED.json',dict(status='complete',units=len(records),comparisons=1152,models_unchanged=True,test_evaluations=0))
    print('E37a COMPLETE',flush=True)
if __name__=='__main__':main()
