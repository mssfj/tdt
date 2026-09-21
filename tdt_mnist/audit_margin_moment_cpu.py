from pathlib import Path
import json
import numpy as np
import torch
from margin_moment_engine import proposal_loss

def main():
    rng=np.random.default_rng(96000);rows=[]
    for kind in ['ce','softplus','sigmoid']:
        for scale in [0.,1.,100.]:
            z=rng.normal(size=(128,10))*scale;y=rng.integers(0,10,128);correct=z[np.arange(128),y]
            margin=np.array([max(v for j,v in enumerate(row) if j!=label)-row[label] for row,label in zip(z,y)])
            mx=z.max(1)
            ref=mx+np.log(np.exp(z-mx[:,None]).sum(1))-correct if kind=='ce' else np.logaddexp(0,margin) if kind=='softplus' else np.exp(-np.logaddexp(0,-margin))
            actual=proposal_loss(torch.tensor(z),torch.tensor(y),kind).numpy()
            shifted=proposal_loss(torch.tensor(z+77),torch.tensor(y),kind).numpy()
            assert np.allclose(actual,ref,rtol=1e-9,atol=3e-9)
            assert np.allclose(shifted,ref,rtol=1e-9,atol=3e-9)
            rows.append(dict(objective=kind,scale=scale,passed=True))
    result=dict(passed=True,numpy_loss_oracle=True,rows=rows)
    (Path(__file__).parent/'margin_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
