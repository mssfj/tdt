from pathlib import Path
import json
import numpy as np
import torch
from guided_swap_moment_engine_v2 import swap_candidates

def oracle(base,score,shape,full):
    b=base.reshape(shape);g=score.astype(np.float64).reshape(shape);pairs=[]
    for row in range(shape[0]):
        choices=[]
        for kind,(a,z) in enumerate([(-1,0),(0,1)]+([(-1,1)] if full else [])):
            ai=np.flatnonzero(b[row]==a);zi=np.flatnonzero(b[row]==z)
            if len(ai) and len(zi):
                vals=(g[row,ai,None]-g[row,zi][None,:])*(z-a)
                # Same score ties: min input index for each value.
                best=float(vals.min());ij=np.argwhere(vals==best)[0]
                choices.append((best,kind,int(ai[ij[0]]),int(zi[ij[1]])))
        if choices:
            cost,kind,i,j=min(choices);pairs.append((cost,row,i,j))
    pairs.sort(key=lambda z:(z[0],z[1]));result=[]
    for k in [0,1,2,4,8,16,32]:
        out=b.copy()
        for cost,row,i,j in pairs[:k//2]:
            if cost<0:out[row,i],out[row,j]=b[row,j],b[row,i]
        result.append(out.flatten())
    return np.stack(result)

def main():
    rng=np.random.default_rng(97000);rows=[]
    for shape in [(4,9),(10,81),(81,90)]:
        for full in [False,True]:
            for case in ['random','zeros','ties','constant_codes','near_unit']:
                n=int(np.prod(shape));b=rng.integers(-1,2,n,dtype=np.int8);g=rng.normal(size=n)
                if case=='near_unit':
                    g=(g*.001).astype(np.float32);g=g/(np.abs(g)+np.float32(1e-8))
                if case=='zeros':g[:]=0
                if case=='ties':g=np.round(g)
                if case=='constant_codes':b[:]=1
                actual=swap_candidates(torch.tensor(b),torch.tensor(g),shape,full).numpy()
                assert np.array_equal(actual,oracle(b,g,shape,full))
                for k,out in zip([0,1,2,4,8,16,32],actual):
                    assert np.sum(out!=b)<=k
                    for value in [-1,0,1]:assert np.array_equal((out.reshape(shape)==value).sum(1),(b.reshape(shape)==value).sum(1))
                rows.append(dict(shape=shape,full=full,case=case,passed=True))
    regression=np.load(Path(__file__).parent/'e97_rank_mismatch.npz')
    b=regression['base'];g=regression['score'];actual=swap_candidates(torch.tensor(b),torch.tensor(g),(81,81),False).numpy()
    assert np.array_equal(actual,oracle(b,g,(81,81),False))
    result=dict(regression_passed=True,passed=True,independent_exhaustive_pair_oracle=True,rows=rows)
    (Path(__file__).parent/'guided_swap_v2_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
