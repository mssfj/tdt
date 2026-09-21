from pathlib import Path
import json
import numpy as np
import torch
from layer_group_proposals import combine,GROUPS,KS

def one(base,score,k):
    edges=[]
    for j,(b,g) in enumerate(zip(base,score)):
        lo=-g if b>-1 else np.inf;hi=g if b<1 else np.inf
        edges.append((min(lo,hi),j,-1 if lo<=hi else 1))
    edges.sort(key=lambda e:(e[0],e[1]));out=base.copy()
    for v,j,d in edges[:k]:
        if v<0:out[j]+=d
    return out

def oracle(bases,scores,rule):
    if len(bases)==1 or rule=='pooled':return np.stack([one(np.concatenate(bases),np.concatenate(scores),k) for k in KS])
    return np.stack([np.concatenate([one(bases[0],scores[0],(k+1)//2),one(bases[1],scores[1],k//2)]) for k in KS])
def main():
    assert [l for group in GROUPS for l in group]==list(range(16))
    rng=np.random.default_rng(100000);rows=[]
    for widths in [(81,),(81,90),(90,81)]:
        for rule in ['pooled','balanced']:
            for case in ['random','zeros','ties']:
                bs=[rng.integers(-1,2,n,dtype=np.int8) for n in widths];gs=[rng.normal(size=n) for n in widths]
                if case=='zeros':gs=[np.zeros_like(g) for g in gs]
                if case=='ties':gs=[np.round(g) for g in gs]
                actual=combine([torch.tensor(b) for b in bs],[torch.tensor(g) for g in gs],rule).numpy()
                assert np.array_equal(actual,oracle(bs,gs,rule))
                for k,z in zip(KS,actual):assert np.count_nonzero(z!=np.concatenate(bs))<=k
                rows.append(dict(widths=widths,rule=rule,case=case,passed=True))
    result=dict(passed=True,numpy_candidate_oracle=True,group_coverage=True,rows=rows)
    (Path(__file__).parent/'layer_group_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(rows))))
if __name__=='__main__':main()
