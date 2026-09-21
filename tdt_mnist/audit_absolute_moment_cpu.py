from pathlib import Path
import json
import numpy as np
import torch
from absolute_moment_engine import accumulate,score

def main():
    rng=np.random.default_rng(103000);rows=[]
    for kind in ['rms','absolute']:
        for case in ['random','zeros','alternating','outlier']:
            seq=rng.normal(size=(100,64))
            if case=='zeros':seq[:]=0
            if case=='alternating':seq=np.tile(np.where(np.arange(100)%2,1.,-1.)[:,None],(1,64))
            if case=='outlier':seq[10]*=1000
            m=np.zeros(64);v=m.copy();tm=torch.zeros(64,dtype=torch.float64);tv=tm.clone()
            for t,g in enumerate(seq,1):
                m=.9*m+.1*g;v=.99*v+.01*(g*g if kind=='rms' else np.abs(g))
                ref=(m/(1-.9**t))/((np.sqrt(v/(1-.99**t)) if kind=='rms' else v/(1-.99**t))+1e-8)
                accumulate(tm,tv,torch.tensor(g),kind)
                assert np.allclose(tm.numpy(),m,rtol=1e-12,atol=1e-12)
                assert np.allclose(tv.numpy(),v,rtol=1e-12,atol=1e-12)
                assert np.allclose(score(tm,tv,t,kind).numpy(),ref,rtol=1e-12,atol=1e-12)
            rows.append(dict(kind=kind,case=case,steps=100,passed=True))
    result=dict(passed=True,numpy_time_series_oracle=True,rows=rows)
    (Path(__file__).parent/'absolute_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
