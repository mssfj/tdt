from pathlib import Path
import json
import numpy as np
import torch
from temperature_moment_engine import temperature_ce

def main():
    rng=np.random.default_rng(91000);rows=[]
    for temp in [.5,1.,2.]:
        for scale in [0.,1.,100.]:
            z=rng.normal(size=(128,10))*scale;y=rng.integers(0,10,size=128)
            a=z/temp;mx=a.max(axis=1)
            ref=temp*(mx+np.log(np.exp(a-mx[:,None]).sum(axis=1))-a[np.arange(len(y)),y])
            actual=temperature_ce(torch.tensor(z),torch.tensor(y),temp).numpy()
            assert np.allclose(actual,ref,atol=1e-12,rtol=1e-12)
            shifted=temperature_ce(torch.tensor(z+77),torch.tensor(y),temp).numpy()
            assert np.allclose(shifted,ref,atol=1e-12,rtol=1e-12)
            rows.append(dict(temperature=temp,scale=scale,passed=True))
    result=dict(passed=True,numpy_logsumexp_oracle=True,rows=rows)
    (Path(__file__).parent/'temperature_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
