"""Independent CPU oracle for nested update budgets."""
from pathlib import Path
import json
import numpy as np
import torch
from budget_moment_engine import budget_candidates

def main():
    rng=np.random.default_rng(78000);rows=[]
    for case in range(3):
        base=rng.integers(-1,2,1024,dtype=np.int8)
        score=rng.normal(size=1024) if case==0 else np.zeros(1024) if case==1 else np.tile([-1.,0.,1.,1.],256)
        choices=[]
        for i in range(len(base)):
            cost,delta=min([(-score[i] if base[i]>-1 else float('inf'),-1),(score[i] if base[i]<1 else float('inf'),1)],key=lambda z:z[0])
            choices.append((cost,i,delta))
        order=sorted(choices,key=lambda z:z[0]);prefix=None
        for maxk in [8,16,32]:
            ks=[0]+[2**i for i in range(maxk.bit_length())];expected=[]
            for k in ks:
                z=base.copy()
                for cost,i,delta in order[:k]:
                    if cost<0:z[i]+=delta
                expected.append(z)
            out=budget_candidates(torch.from_numpy(base),torch.from_numpy(score),ks).numpy()
            assert np.array_equal(out,np.stack(expected))
            assert np.isin(out,[-1,0,1]).all() and (np.abs(out-base)<=1).all()
            for k,z in zip(ks,out):assert np.count_nonzero(z!=base)<=k
            if prefix is None:prefix=out.copy()
            else:assert np.array_equal(out[:len(prefix)],prefix)
            rows.append(dict(case=case,maxk=maxk,passed=True))
    result=dict(passed=True,numpy_oracle=True,common_k8_prefix=True,rows=rows)
    (Path(__file__).parent/'small_budget_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
