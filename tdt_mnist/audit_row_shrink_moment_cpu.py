from pathlib import Path
import json
import numpy as np
import torch
from row_shrink_moment_engine import normalized_score
from budget_moment_engine import budget_candidates

def main():
    rng=np.random.default_rng(90000);rows=[]
    for shape in [(81,90),(81,81),(10,81)]:
        for alpha in [0.,.5,1.]:
            for case in ['zeros','random','sparse']:
                n=int(np.prod(shape));m=rng.normal(size=shape);v=rng.uniform(.01,2,size=shape)
                if case=='zeros':m[:]=0;v[:]=0
                if case=='sparse':m[:,::2]=0;v[:,::2]=0
                t=17;vv=v/(1-.99**t);mix=np.empty(shape)
                for i in range(shape[0]):
                    for j in range(shape[1]):mix[i,j]=(1-alpha)*vv[i,j]+alpha*sum(vv[i])/shape[1]
                expected=(m/(1-.9**t)/(np.sqrt(mix)+1e-8)).flatten()
                score=normalized_score(torch.tensor(m.flatten()),torch.tensor(v.flatten()),t,shape,alpha)
                assert np.allclose(score.numpy(),expected,rtol=1e-12,atol=1e-12)
                assert torch.isfinite(score).all()
                base=rng.integers(-1,2,size=n,dtype=np.int8);ks=(0,1,2,4,8,16,32)
                actual=budget_candidates(torch.tensor(base),score,ks).numpy()
                edges=[]
                for j in range(n):
                    minus=-expected[j] if base[j]>-1 else np.inf
                    plus=expected[j] if base[j]<1 else np.inf
                    delta=-1 if minus<=plus else 1;cost=min(minus,plus)
                    edges.append((cost,j,delta if cost<0 else 0))
                edges.sort(key=lambda z:(z[0],z[1]))
                for k,a in zip(ks,actual):
                    ref=base.copy()
                    for cost,j,d in edges[:k]:ref[j]+=d
                    assert np.array_equal(a,ref)
                rows.append(dict(shape=shape,alpha=alpha,case=case,passed=True))
    result=dict(passed=True,numpy_score_and_candidate_oracle=True,rows=rows)
    (Path(__file__).parent/'row_shrink_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
