"""CPU oracle for fractional normalization, including the RMS special case."""
from pathlib import Path
import json
import numpy as np
import torch
from fractional_moment_engine import fractional_candidates

def main():
    rng=np.random.default_rng(77000);rows=[]
    for case in range(3):
        base=rng.integers(-1,2,97,dtype=np.int8)
        first=rng.normal(size=97) if case==0 else np.zeros(97) if case==1 else np.tile([-1.,0.,1.],33)[:97]
        second=rng.uniform(.01,2.,97) if case==0 else np.ones(97)
        t=7
        for power in [.25,.375,.5]:
            score=(first/(1-.9**t))/((second/(1-.99**t))**power+1e-8)
            choices=[]
            for i in range(len(base)):
                costs=[(-score[i] if base[i]>-1 else float('inf'),-1),(score[i] if base[i]<1 else float('inf'),1)]
                cost,delta=min(costs,key=lambda z:z[0]);choices.append((cost,i,delta))
            order=sorted(choices,key=lambda z:z[0])[:32];expected=[]
            for k in [0,1,2,4,8,16,32]:
                z=base.copy()
                for cost,i,delta in order[:k]:
                    if cost<0:z[i]+=delta
                expected.append(z)
            tensors=[torch.from_numpy(a) for a in [base,first,second]]
            actual=fractional_candidates(*tensors,t,power)
            assert np.array_equal(actual.numpy(),np.stack(expected))
            assert torch.all(actual.abs()<=1) and torch.all((actual-tensors[0]).abs()<=1)
            if power==.5:
                b,f,v=tensors;g=(f/(1-.9**t))/((v/(1-.99**t)).sqrt()+1e-8)
                costs=torch.stack([torch.where(b>-1,-g,torch.inf),torch.where(b<1,g,torch.inf)],1)
                values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32];delta=(2*edge[ix]-1)*(values[ix]<0)
                for k,z in zip([0,1,2,4,8,16,32],actual):
                    ref=b.clone();ref[ix[:k]]=(ref[ix[:k]].long()+delta[:k]).to(torch.int8);assert torch.equal(z,ref)
            rows.append(dict(case=case,power=power,passed=True))
    result=dict(passed=True,numpy_oracle=True,rms_special_case=True,rows=rows)
    (Path(__file__).parent/'fractional_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
