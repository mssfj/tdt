"""Independent NumPy time-series oracle for sensitivity moments."""
from pathlib import Path
import json
import numpy as np
import torch
from innovation_moment_engine import accumulate

def main():
    rng=np.random.default_rng(80000);rows=[]
    sequences=[np.zeros((50,64)),np.ones((50,64)),np.tile(np.array([1.,-1.]),25)[:,None]*np.ones((1,64)),rng.normal(size=(50,64))]
    for case,seq in enumerate(sequences):
        for mode in ['rms','innovation']:
            m=np.zeros(64);v=np.zeros(64);tm=torch.zeros(64,dtype=torch.float64);tv=tm.clone();err=0.
            for t,g in enumerate(seq,1):
                m=.9*m+.1*g;residual=g if mode=='rms' else g-m;v=.99*v+.01*residual**2
                accumulate(tm,tv,torch.from_numpy(g),mode)
                assert np.allclose(tm.numpy(),m,rtol=1e-12,atol=1e-12) and np.allclose(tv.numpy(),v,rtol=1e-12,atol=1e-12)
                score=(tm/(1-.9**t))/((tv/(1-.99**t)).sqrt()+1e-8)
                assert torch.isfinite(score).all() and (tv>=0).all()
                err=max(err,float(np.max(abs(tv.numpy()-v))))
            rows.append(dict(case=case,mode=mode,steps=50,max_second_error=err,passed=True))
    result=dict(passed=True,numpy_time_series_oracle=True,rows=rows)
    (Path(__file__).parent/'innovation_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
