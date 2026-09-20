"""Registered E35/E36 diagnosis; no training and no test dataset access."""
import hashlib, json, time, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE, SHAPES, OFF, setup, initial, datasets, matrices, forward, evaluate, dump
from experiment_v60 import trace, suffix, projected
ROOT = HERE / 'results/e35-e36-v60-20260920'
ZIP = HERE.parent / 'doc/TDT-v6.0_第一段階_実験データ.zip'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def recover():
    with zipfile.ZipFile(ZIP) as z:
        for n in z.namelist():
            if '/runs/E34-' not in n or not n.endswith(('/best.pt','/summary.json')): continue
            p=HERE.parent/n
            assert p.resolve().is_relative_to(HERE.parent.resolve())
            content=z.read(n)
            if p.exists(): assert p.read_bytes()==content
            else: p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    for p in [Path(__file__),HERE/'E35_E36_PROTOCOL.md',HERE/'experiment_v60.py',HERE/'experiment_v59.py']:
        dest=ROOT/'sources'/p.name;dest.parent.mkdir(exist_ok=True)
        if dest.exists(): assert dest.read_bytes()==p.read_bytes()
        else: dest.write_bytes(p.read_bytes())
    recover();setup();data=datasets();tx,ty=data[0];ox,oy=data[2][0][:512],data[2][1][:512]
    dump(ROOT/'manifest.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),zip_sha256=sha(ZIP),test_evaluations=0,stages=['initial','best'],missing_stages=[30,120,600],seeds=[0,1,2],layers=list(range(16)),repeats=4))
    audit=[];records=[];started=time.perf_counter()
    for seed in range(3):
      for stage in ['initial','best']:
        source=None
        if stage=='initial': c,s=initial(seed)
        else:
            p=HERE/f'results/e31-e34-v60-20260916/runs/E34-output-s{seed}/best.pt'
            ck=torch.load(p,map_location='cpu',weights_only=False);c,s=ck['codes'],ck['scales'];source=sha(p)
            measured=evaluate(c,s,data[1],.5)
            expected=json.loads(p.with_name('summary.json').read_text())['best_validation']
            assert abs(measured['loss']-expected['loss'])<1e-6,(measured,expected)
            audit.append(dict(seed=seed,validation=measured,expected=expected,sha256=source))
        c,s=c.cuda(),s.cuda();before=c.clone();m=matrices(c,s)
        t=trace(tx[:32],m);assert torch.equal(t['logits'],forward(tx[:32],m,.5))
        for l in range(16): assert torch.equal(suffix(t['outputs'][l],l,t,m),t['logits'])
        for layer in range(16):
          for repeat in range(4):
            ident=f'{stage}-s{seed}-l{layer}-r{repeat}';out=ROOT/'diagnostics'/f'{ident}.json'
            if out.exists(): records.append(json.loads(out.read_text()));continue
            rng=np.random.default_rng(650000+seed*10000+(stage=='best')*1000+layer*10+repeat)
            ids=rng.choice(len(tx),256,replace=False);x,y=tx[ids[:128]],ty[ids[:128]];gx,gy=tx[ids[128:]],ty[ids[128:]]
            torch.cuda.synchronize();start=time.perf_counter();t=trace(x,m);z=t['outputs'][layer]
            eps=.05*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1);est=torch.zeros_like(z)
            for j in range(16):
                v=torch.as_tensor(rng.choice([-1.,1.],z.shape),device='cuda',dtype=z.dtype)
                lp=F.cross_entropy(suffix(z+eps*v,layer,t,m),y,reduction='none')
                lm=F.cross_entropy(suffix(z-eps*v,layer,t,m),y,reduction='none')
                est+=(lp-lm)[:,None]/(2*eps)*v/16
            g=est.T@t['inputs'][layer]/128*s[layer]
            base=c[OFF[layer]:OFF[layer+1]].view(SHAPES[layer]).float();d=projected(base,g,8)
            idx=torch.where(d.flatten()!=0)[0];idx=idx[torch.argsort((g*d).flatten()[idx],stable=True)]
            singles=[]
            for i in idx:
                one=torch.zeros_like(d);one.flatten()[i]=d.flatten()[i];singles.append(one)
            torch.cuda.synchronize();proposal_seconds=time.perf_counter()-start
            batches=[(x,y),(gx,gy),(ox,oy)]
            baselines=[F.cross_entropy(forward(bx,m,.5),by) for bx,by in batches]
            def actual(delta):
                assert bool(((base+delta).abs()<=1).all()) and bool((delta.abs()<=1).all())
                work=m.copy();work[layer]=(base+delta)*s[layer]
                return [float(F.cross_entropy(forward(bx,work,.5),by)-bl) for (bx,by),bl in zip(batches,baselines)]
            vals=[actual(one) for one in singles];joint=actual(d);first=vals[0] if vals else [0.,0.,0.]
            summed=np.array(vals).sum(0).tolist() if vals else [0.,0.,0.]
            torch.cuda.synchronize()
            row=dict(id=ident,seed=seed,stage=stage,layer=layer,repeat=repeat,source_sha256=source,indices=idx.tolist(),changes=d.flatten()[idx].tolist(),predicted=(g*d).flatten()[idx].tolist(),single_deltas=vals,k1_delta=first,k8_delta=joint,interference=(np.array(joint)-summed).tolist(),batch_order=['proposal','guard','diagnostic'],proposal_seconds=proposal_seconds,total_seconds=time.perf_counter()-start,proposal_layer_examples=128*16+32*128*(15-layer),evaluation_layer_examples=(2+len(singles))*768*16,test_evaluations=0)
            dump(out,row);records.append(row)
          print('COMPLETE',stage,seed,layer,flush=True)
        assert torch.equal(c,before)
    dump(ROOT/'audit.json',dict(passed=True,best_validation=audit,reconstruction_layers=16,models_unchanged=True,test_evaluations=0))
    summary=[]
    for stage in ['initial','best']:
      for seed in range(3):
        rows=[r for r in records if r['stage']==stage and r['seed']==seed]
        singles=[v for r in rows for v in r['single_deltas']]
        result=dict(stage=stage,seed=seed,units=len(rows),zero_proposals=sum(not r['indices'] for r in rows),selected_single_count=len(singles),selected_sign_accuracy=float(np.mean([v[0]<0 for v in singles])),mean_predicted=float(np.mean([v for r in rows for v in r['predicted']])),mean_single_actual=float(np.mean([v[0] for v in singles])),mean_interference=np.mean([r['interference'] for r in rows],0).tolist())
        for k in ['k1','k8']:
            ds=[r[k+'_delta'] for r in rows];accepted=[v for v in ds if v[1]<0]
            result[k]=dict(raw_diagnostic=float(np.mean([v[2] for v in ds])),guarded_diagnostic=float(np.mean([v[2] if v[1]<0 else 0 for v in ds])),guard_acceptance=len(accepted)/len(ds),guard_false_improvement=float(np.mean([v[2]>=0 for v in accepted])) if accepted else None)
        summary.append(result)
    dump(ROOT/'summary.json',dict(groups=summary,units=len(records),elapsed_seconds=time.perf_counter()-started,test_evaluations=0))
    dump(ROOT/'FINISHED.json',dict(status='complete',units=len(records),test_evaluations=0))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
