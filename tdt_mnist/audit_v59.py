"""E23-preflight and E30 final saved-model / transition verification."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import ROOT,setup,datasets,evaluate,choose,dump,N,SHAPES
from train import accumulate,select_actions
from allocation_engines import private_function
from gpu_graph_optimizations import UniformTorch

def votes():
    setup();rng=np.random.default_rng(235900);trials=0
    for K in [16,64,128,256]:
        for retain in [False,True]:
            for size in [1,32,128]:
                cur=rng.integers(-1,2,size,dtype=np.int8)
                ed=np.where(cur[None,:]==0,rng.integers(2,size=(K,size)),np.where(cur[None,:]==-1,0,1))
                signals=rng.normal(0,2,size=(K,size)).astype(np.float32)
                uniforms=rng.random((K,size),dtype=np.float32)
                c=rng.integers(-127,128,(size,2)).astype(np.int8) if retain else np.zeros((size,2),np.int8)
                reference=torch.from_numpy(c.copy());actual=c.astype(np.float64);local=torch.arange(size)
                proxy=UniformTorch(torch.from_numpy(uniforms[0]));fn=private_function(accumulate,{'torch':proxy})
                for j in range(K):
                    proxy.uniform=torch.from_numpy(uniforms[j])
                    fn(reference,local,torch.from_numpy(ed[j]),torch.from_numpy(signals[j]),None,1.,127)
                    v=np.sign(signals[j])*(uniforms[j]<np.minimum(np.abs(signals[j]),1))
                    actual[np.arange(size),ed[j]]=np.clip(actual[np.arange(size),ed[j]]+v,-127,127)
                    assert np.array_equal(actual,reference.numpy())
                trials+=1
    dump(ROOT/'E23-vote-audit.json',dict(passed=True,cases=trials,reference='train.accumulate',including_saturation=True,test_evaluations=0))
    print('vote audit pass',trials,flush=True)

def saved():
    setup();_,val,_=datasets();rows=[]
    for path in sorted(ROOT.glob('runs/*/summary.json')):
        summary=json.loads(path.read_text());out=path.parent
        ck=torch.load(out/'best.pt',weights_only=False)
        assert ck['codes'].numel()==N and ck['scales'].numel()==16
        assert ck['codes'].dtype==torch.int8 and torch.all(ck['codes'].abs()<=1)
        assert torch.isfinite(ck['scales']).all() and (ck['scales']>0).all()
        v=evaluate(ck['codes'],ck['scales'],val,ck['config']['gain'])
        assert abs(v['loss']-summary['best_validation']['loss'])<1e-7
        assert v['accuracy']==summary['best_validation']['accuracy']
        rows.append(dict(id=out.name,best_step=ck['step'],validation_reproduced=True,checkpoint_sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest(),source_sha256=hashlib.sha256((out/'source.py').read_bytes()).hexdigest() if (out/'source.py').exists() else None))
    dump(ROOT/'E30-checkpoint-audit.json',dict(passed=True,runs=rows,test_re_evaluations=0))
    print('checkpoint audit pass',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['votes','saved']);a=p.parse_args()
    votes() if a.action=='votes' else saved()
