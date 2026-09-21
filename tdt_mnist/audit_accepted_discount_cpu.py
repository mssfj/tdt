from pathlib import Path
import json
import numpy as np
import torch
from accepted_discount_engine import discount_first

def main():
    rng=np.random.default_rng(92000);rows=[]
    for retention in [0.,.5,1.]:
        m=np.zeros(64);v=m.copy();tm=torch.zeros(64,dtype=torch.float64);tv=tm.clone()
        for t in range(1,101):
            g=rng.normal(size=64);mask=rng.random(64)<.2;accepted=t%3!=0
            m=.9*m+.1*g;v=.99*v+.01*g*g
            tm.mul_(.9).add_(torch.tensor(g),alpha=.1);tv.mul_(.99).addcmul_(torch.tensor(g),torch.tensor(g),value=.01)
            if accepted:
                m[mask]*=retention;discount_first(tm,torch.tensor(mask),retention)
            assert np.allclose(tm.numpy(),m,rtol=1e-12,atol=1e-12)
            assert np.allclose(tv.numpy(),v,rtol=1e-12,atol=1e-12)
        rows.append(dict(retention=retention,steps=100,passed=True))
    result=dict(passed=True,numpy_event_sequence=True,rows=rows)
    (Path(__file__).parent/'accepted_discount_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
