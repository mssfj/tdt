"""Independent exhaustive CPU oracle for full ternary candidate construction."""
from pathlib import Path
import json
import numpy as np
import torch
from fullstate_moment_engine import fullstate_candidates

def main():
    rng=np.random.default_rng(75000);records=[]
    cases=[(rng.integers(-1,2,97,dtype=np.int8),rng.normal(size=97)),(np.tile(np.array([-1,0,1],dtype=np.int8),20),np.zeros(60)),(np.tile(np.array([-1,0,1],dtype=np.int8),20),np.tile(np.array([-1.,0.,1.]),20))]
    for case,(base,score) in enumerate(cases):
        decisions=[]
        for i in range(len(base)):
            choices=[(float(score[i])*(new-int(base[i])),new) for new in [-1,0,1]]
            value,target=min(choices,key=lambda t:t[0]);decisions.append((value,i,target))
        ranked=sorted(decisions,key=lambda t:t[0])[:32]
        expected=[]
        for k in [0,1,2,4,8,16,32]:
            z=base.copy()
            for value,i,target in ranked[:k]:
                if value<0:z[i]=target
            expected.append(z)
        actual=fullstate_candidates(torch.from_numpy(base),torch.from_numpy(score)).numpy()
        assert np.array_equal(actual,np.stack(expected))
        assert np.isin(actual,[-1,0,1]).all() and np.array_equal(actual[0],base)
        for k,z in zip([0,1,2,4,8,16,32],actual):assert np.count_nonzero(z!=base)<=k
        records.append(dict(case=case,passed=True,sign_flips=int(np.count_nonzero(np.abs(actual.astype(int)-base)>1))))
    assert any(r['sign_flips']>0 for r in records)
    result=dict(passed=True,independent_numpy_oracle=True,cases=records)
    (Path(__file__).parent/'fullstate_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
