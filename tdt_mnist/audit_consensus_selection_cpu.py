from pathlib import Path
import json
import numpy as np
from consensus_selection import select_consensus

def main():
    rng=np.random.default_rng(108000);cases=[([1.,.5,.7],[1.,1.1,.8]),([1.,1.,1.],[1.,1.,1.]),([1.,.7,.7],[1.,.8,.8]),([1.,1.1,.9],[1.,.9,1.1])]
    cases+=[(rng.normal(size=7),rng.normal(size=7)) for _ in range(100)]
    count=0
    for a,b in cases:
        for rule in ['mean','worst']:
            eligible=[]
            for k in range(1,len(a)):
                x=float(a[k])-float(a[0]);y=float(b[k])-float(b[0])
                if x<0 and y<0:eligible.append(((x+y)/2 if rule=='mean' else max(x,y),k))
            ref=min(eligible)[1] if eligible else 0
            assert select_consensus(a,b,rule)==ref;count+=1
    result=dict(passed=True,independent_enumeration=True,cases=count)
    (Path(__file__).parent/'consensus_selection_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
