from pathlib import Path
import json
import numpy as np
import torch
from guided_direct_engine import shortlist

def main():
    rng=np.random.default_rng(93000);rows=[]
    for count in [32,64]:
        for case in ['random','zeros','ties']:
            base=rng.integers(-1,2,729,dtype=np.int8);score=rng.normal(size=729)
            if case=='zeros':score[:]=0
            if case=='ties':score=np.round(score)
            costs=[min(-g if b>-1 else np.inf,g if b<1 else np.inf) for b,g in zip(base,score)]
            expected=sorted(range(len(base)),key=lambda j:(costs[j],j))[:count]
            actual=shortlist(torch.tensor(base),torch.tensor(score),count).tolist()
            assert actual==expected
            rows.append(dict(count=count,case=case,passed=True))
    result=dict(passed=True,numpy_legal_edge_ranking=True,rows=rows)
    (Path(__file__).parent/'guided_direct_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
