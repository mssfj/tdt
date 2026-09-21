from pathlib import Path
import json
import numpy as np
import torch
from second_temporal_moment_engine import accumulate

def main():
    rng=np.random.default_rng(81000);rows=[]
    sequences=[np.zeros((50,64)),np.ones((50,64)),np.tile([1.,-1.],25)[:,None]*np.ones((1,64)),rng.normal(size=(50,64))]
    for case,seq in enumerate(sequences):
        for beta2 in [.9,.99,.999]:
            beta=.9
            m=np.zeros(64);v=m.copy();tm=torch.zeros(64,dtype=torch.float64);tv=tm.clone()
            for t,g in enumerate(seq,1):
                m=beta*m+(1-beta)*g;v=beta2*v+(1-beta2)*g*g
                accumulate(tm,tv,torch.from_numpy(g),beta,beta2)
                expected=(m/(1-beta**t))/(np.sqrt(v/(1-beta2**t))+1e-8)
                actual=(tm/(1-beta**t))/((tv/(1-beta2**t)).sqrt()+1e-8)
                assert np.allclose(tm.numpy(),m,rtol=1e-12,atol=1e-12)
                assert np.allclose(tv.numpy(),v,rtol=1e-12,atol=1e-12)
                assert np.allclose(actual.numpy(),expected,rtol=1e-12,atol=1e-12)
                assert torch.isfinite(actual).all() and (tv>=0).all()
            rows.append(dict(case=case,beta=beta,beta2=beta2,steps=50,passed=True))
    result=dict(passed=True,numpy_time_series_oracle=True,rows=rows)
    (Path(__file__).parent/'second_temporal_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
