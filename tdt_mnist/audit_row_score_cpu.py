import json
from pathlib import Path
import numpy as np
import torch
from row_score_moment_engine import normalize_rows
rng=np.random.default_rng(120);cases=0
for shape in [(10,81),(81,81),(81,90)]:
 for trial in range(20):
  q=rng.normal(size=shape).astype(np.float32)
  q*=np.logspace(-4,2,shape[0],dtype=np.float32)[:,None]
  if trial==0:q[:]=0
  elif trial==1:q[0]=0
  for power in [0,.5,1]:
   actual=normalize_rows(torch.from_numpy(q.flatten()),shape,power).numpy()
   d=q.astype(np.float64);scale=np.maximum(np.sqrt(np.mean(d*d,axis=1,keepdims=True)),1e-8)
   expected=(d/scale**power).flatten()
   assert np.allclose(actual,expected,rtol=2e-6,atol=1e-7)
   cases+=1
Path(__file__).with_name('row_score_cpu_audit.json').write_text(json.dumps(dict(passed=True,cases=cases)))
print('passed',cases)
