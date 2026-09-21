from pathlib import Path
import json,numpy as np,torch
from probability_moment_engine import proposal_loss
def main():
    rng=np.random.default_rng(1172000);count=0
    for case in range(104):
        z=rng.normal(size=(32,10)).astype('float32');y=rng.integers(0,10,size=32)
        if case==0:z[:]=0
        if case==1:z+=100
        if case==2:z*=100
        if case==3:y=z.argmax(1)
        zz=z.astype('float64');m=zz.max(1);ex=np.exp(zz-m[:,None]);p=ex/ex.sum(1)[:,None];target=np.eye(10)[y]
        sq=((p-target)**2).sum(1);ce=m+np.log(ex.sum(1))-zz[np.arange(32),y]
        for mode,ref in [('ce',ce),('brier',sq),('mix',ce+.5*sq)]:
            got=proposal_loss(torch.from_numpy(z),torch.from_numpy(y),mode).numpy()
            assert np.max(abs(got-ref))<1e-4,(case,mode);count+=1
    Path(__file__).with_name('probability_loss_cpu_audit.json').write_text(json.dumps(dict(passed=True,cases=count))+'\n');print(count,'cases passed')
if __name__=='__main__':main()
