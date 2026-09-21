import json
from pathlib import Path
import numpy as np
import torch
from agreement_moment_engine import agreement_candidates

def oracle(base,score,current):
    pairs=[]
    for i,b in enumerate(base):
        options=[(float(score[i])*d,d) for d in [-1,1] if -1<=int(b)+d<=1 and float(score[i])*d<0 and float(current[i])*d<0]
        if options:
            v,d=min(options);pairs.append((v,i,d))
    pairs.sort(key=lambda v:(v[0],v[1]));out=[]
    for k in [0,1,2,4,8,16,32]:
        z=base.copy()
        for _,i,d in pairs[:k]:z[i]+=d
        out.append(z)
    return np.stack(out)

def main():
    rng=np.random.default_rng(1132000)
    for case in range(204):
        b=rng.integers(-1,2,size=81,dtype=np.int8);s=rng.normal(size=81).astype('float32');g=rng.normal(size=81).astype('float32')
        if case==0:g=s.copy()
        if case==1:g=-s
        if case==2:g[:]=0
        if case==3:s=np.sign(s).astype('float32');g=np.sign(g).astype('float32')
        out=agreement_candidates(torch.from_numpy(b),torch.from_numpy(s),torch.from_numpy(g)).numpy()
        assert np.array_equal(out,oracle(b,s,g)),case
    p=Path(__file__).with_name('agreement_cpu_audit.json');p.write_text(json.dumps(dict(passed=True,cases=204))+'\n');print('204 cases passed')
if __name__=='__main__':main()
