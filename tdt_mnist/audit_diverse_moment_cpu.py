from pathlib import Path
import json
import numpy as np
import torch
from diverse_moment_engine import diverse_candidates
from budget_moment_engine import budget_candidates

def oracle(base,score,noise,strength):
    costs=[];deltas=[]
    for b,g in zip(base,score):
        lo=-g if b>-1 else np.inf;hi=g if b<1 else np.inf
        costs.append(min(lo,hi));deltas.append((-1 if lo<=hi else 1) if min(lo,hi)<0 else 0)
    pool=sorted(range(len(base)),key=lambda i:(costs[i],i))[:256]
    scale=np.mean(np.abs([costs[i] for i in pool]))
    pert=[costs[i]-strength*scale*n if costs[i]<0 else np.inf for i,n in zip(pool,noise)]
    order=sorted(range(256),key=lambda i:(pert[i],i))[:32]
    result=[]
    for k in [0,1,2,4,8,16,32]:
        z=base.copy()
        for j in order[:k]:i=pool[j];z[i]+=deltas[i]
        result.append(z)
    return np.stack(result)

def main():
    rng=np.random.default_rng(95000);rows=[]
    for strength in [0.,.25,1.]:
        for case in ['random','zeros','ties','blocked']:
            base=rng.integers(-1,2,729,dtype=np.int8);score=rng.normal(size=729);noise=rng.gumbel(size=256)
            if case=='zeros':score[:]=0
            if case=='ties':score=np.round(score)
            if case=='blocked':base[:]=1;score[:]=-1
            actual=diverse_candidates(torch.tensor(base),torch.tensor(score),torch.tensor(noise),strength).numpy()
            assert np.array_equal(actual,oracle(base,score,noise,strength))
            if strength==0:
                old=budget_candidates(torch.tensor(base),torch.tensor(score),(0,1,2,4,8,16,32)).numpy();assert np.array_equal(actual,old)
            rows.append(dict(strength=strength,case=case,passed=True))
    result=dict(passed=True,numpy_oracle=True,zero_strength_matches_baseline=True,rows=rows)
    (Path(__file__).parent/'diverse_moment_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
