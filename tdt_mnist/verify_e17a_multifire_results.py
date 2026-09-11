"""Final saved-model validation and provenance check; never evaluates test data."""
import argparse
import json
import sys
from pathlib import Path
import torch
from run_e17a_multifire import settings, ResidualTDT
from run_residual_e17 import setup,load_data,evaluate,sha,dump


def verify(root,data):
    setup()
    status=json.loads((root/'status.json').read_text())
    assert status['training_complete'] and status['completed']==12
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['ks']==[1,8,16,32] and manifest['b']==128 and manifest['seeds']==[0,1,2] and manifest['steps']==12000
    for name,value in manifest['sources'].items():
        assert sha(root/'sources'/name)==value
    for name,value in manifest['data'].items():
        assert sha(data/'MNIST/raw'/name)==value
    _,(vx,vy),_=load_data(settings(0,1,data),torch.device('cpu'))
    rows=[]
    for k in (1,8,16,32):
        for seed in range(3):
            out=root/'runs'/f'b128-k{k}-seed{seed}'
            saved=torch.load(out/'model.pt',weights_only=False,map_location='cpu')
            checkpoint=torch.load(out/'checkpoint.pt',weights_only=False,map_location='cpu')
            summary=json.loads((out/'summary.json').read_text())
            assert checkpoint['step']==12000
            assert torch.equal(saved['weights'],checkpoint['weights']) and saved['scale']==checkpoint['scale']
            model=ResidualTDT(seed,8,76,'a8');model.weights.copy_(saved['weights'])
            result=evaluate(model,vx,vy)
            assert result==summary['final_validation'],(k,seed,result,summary['final_validation'])
            rows.append(dict(k=k,seed=seed,validation=result,checkpoint_model_equal=True))
    dump(root/'saved_model_validation_audit.json',dict(passed=True,runs=rows,
         source_hashes_match=True,data_hashes_match=True,test_evaluated=False))
    print('Saved-model validation, checkpoints, frozen sources and data: all 12 passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data')
    args=p.parse_args();verify(args.root,args.data)
