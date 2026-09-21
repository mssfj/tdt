from pathlib import Path
import json
import numpy as np
import torch
from displacement_moment_engine import displacement_score

def main():
    rng=np.random.default_rng(107000);rows=[]
    for power in [.5,1.]:
        for case in ['random','zeros','unequal','duplicate']:
            x=rng.normal(size=(128,81));g=rng.normal(size=(10,81))
            if case=='zeros':x[:]=0
            if case=='unequal':x[:,0]*=100;x[:,1]*=1e-6
            if case=='duplicate':x[:,1]=x[:,0]
            q=np.array([sum(x[:,j]**2)/len(x) for j in range(x.shape[1])]);metric=q/max(q.mean(),1e-12)+.1
            expected=g/metric[None,:]**power
            a,m=displacement_score(torch.tensor(g),torch.tensor(x),power)
            assert np.allclose(a.numpy(),expected,rtol=1e-12,atol=1e-12)
            assert np.allclose(m.numpy(),metric,rtol=1e-12,atol=1e-12)
            assert torch.isfinite(a).all() and torch.all(m>=.1)
            rows.append(dict(power=power,case=case,passed=True))
    result=dict(passed=True,numpy_input_metric_oracle=True,rows=rows)
    (Path(__file__).parent/'displacement_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
