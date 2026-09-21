import json
from pathlib import Path
import numpy as np
import torch
from rank_window_engine import window_candidates

def oracle(base,score,skip):
    pairs=[]
    for i,b in enumerate(base):
        options=[(float(score[i])*d,d) for d in [-1,1] if -1<=int(b)+d<=1 and float(score[i])*d<0]
        if options:
            v,d=min(options);pairs.append((v,i,d))
    pairs.sort(key=lambda v:(v[0],v[1]));pairs=pairs[skip:skip+32];out=[]
    for k in [0,1,2,4,8,16,32]:
        z=base.copy()
        for _,i,d in pairs[:k]:z[i]+=d
        out.append(z)
    return np.stack(out)
def main():
    rng=np.random.default_rng(1142000);count=0
    for case in range(104):
        b=rng.integers(-1,2,size=128,dtype=np.int8);s=rng.normal(size=128).astype('float32')
        if case==0:s[:]=0
        if case==1:s=np.sign(s).astype('float32')
        if case==2:b[:]=1;s[:]=-1
        if case==3:s[:120]=0
        for skip in [0,16,64,256]:
            out=window_candidates(torch.from_numpy(b),torch.from_numpy(s),skip).numpy()
            assert np.array_equal(out,oracle(b,s,skip)),(case,skip);count+=1
    Path(__file__).with_name('rank_window_cpu_audit.json').write_text(json.dumps(dict(passed=True,cases=count))+'\n');print(count,'cases passed')
if __name__=='__main__':main()
