import json
from pathlib import Path
import numpy as np
import torch
from classification_score_evaluator import classification_score

def oracle(z,y,penalty):
    z=np.asarray(z,dtype=np.float64);m=z.max(axis=1)
    ce=np.mean(m+np.log(np.exp(z-m[:,None]).sum(axis=1))-z[np.arange(len(y)),y])
    return float(ce+penalty*np.mean(z.argmax(axis=1)!=y))
def main():
    rng=np.random.default_rng(1152000);count=0
    for case in range(104):
        z=rng.normal(size=(32,10)).astype('float32');y=rng.integers(0,10,size=32)
        if case==0:z[:]=0
        if case==1:z+=100
        if case==2:z*=100
        if case==3:y=z.argmax(axis=1)
        for penalty in [0.,.1,.5]:
            value=float(classification_score(torch.from_numpy(z),torch.from_numpy(y),penalty));ref=oracle(z,y,penalty)
            assert abs(value-ref)<1e-4,(case,penalty,value,ref);count+=1
    Path(__file__).with_name('classification_score_cpu_audit.json').write_text(json.dumps(dict(passed=True,cases=count))+'\n');print(count,'cases passed')
if __name__=='__main__':main()
