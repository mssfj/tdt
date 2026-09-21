from pathlib import Path
import json
import numpy as np
import torch
from clipped_sensitivity_engine import clip_sensitivity

def main():
    rng=np.random.default_rng(102000);rows=[]
    for ratio in [0.,.25,1.]:
        for case in ['random','zeros','outlier','tiny']:
            a=rng.normal(size=(128,81))
            if case=='zeros':a[:]=0
            if case=='outlier':a[0]*=1000
            if case=='tiny':a*=1e-20
            norms=np.array([np.sqrt(sum(row*row)/len(row)) for row in a]);threshold=ratio*norms.mean()
            ref=a.copy() if ratio==0 else np.array([row*min(1.,threshold/max(n,1e-12)) for row,n in zip(a,norms)])
            actual=clip_sensitivity(torch.tensor(a),ratio).numpy()
            assert np.allclose(actual,ref,rtol=1e-12,atol=1e-30)
            assert np.all(np.abs(actual)<=np.abs(a)+1e-30)
            rows.append(dict(ratio=ratio,case=case,passed=True))
    result=dict(passed=True,numpy_per_example_oracle=True,rows=rows)
    (Path(__file__).parent/'clipped_sensitivity_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
