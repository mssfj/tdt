"""CPU-only audit of E112 original initialization and frozen source integrity."""
from pathlib import Path
import hashlib,json
import torch
from experiment_v59 import HERE,initial,dump
R=HERE/'results/e112-v60-20260921'
def main():
    hashes=json.loads((R/'source_hashes.json').read_text())
    for n,h in hashes.items():
        assert hashlib.sha256((R/'sources'/n).read_bytes()).hexdigest()==h
        if (HERE/n).exists():assert hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h
    rows=[]
    for seed in range(3):
        p=R/f'trajectories/s{seed}/initial.pt'
        if not p.exists():continue
        ck=torch.load(p,map_location='cpu',weights_only=False);c,s=initial(seed)
        assert torch.equal(ck['codes'],c) and torch.equal(ck['scales'],s)
        assert ck['codes'].dtype==torch.int8 and ck['codes'].numel()==99954 and not ck['codes'].requires_grad
        assert ck['scales'].numel()==16 and (ck['scales']>0).all() and not ck['scales'].requires_grad
        assert [st['beta'] for st in ck['config']['stages']]==[.9,.9,.9]
        assert [st['eval_batch'] for st in ck['config']['stages']]==[512,2048,8192]
        assert [st['batch'] for st in ck['config']['stages']]==[128,512,8192]
        assert len(ck['evidence'])==16
        for st in ck['evidence']:assert st['beta']==.9 and st['t']==0 and torch.count_nonzero(st['first'])==0 and torch.count_nonzero(st['second'])==0
        rows.append(dict(seed=seed,original_codes_scales_equal=True,zero_statistics=True,passed=True))
    result=dict(status='passed' if rows else 'waiting_initial_checkpoint',frozen_sources_verified=len(hashes),rows=rows,test_evaluations=0)
    dump(R/'initial_and_source_audit.json',result);print(json.dumps(result))
if __name__=='__main__':main()
