from pathlib import Path
import json,numpy as np,torch
from focal_moment_engine import proposal_loss
def main():
    rng=np.random.default_rng(1192000);count=0
    for case in range(105):
        z=rng.normal(size=(32,10)).astype('float32');y=rng.integers(0,10,size=32)
        if case==0:z[:]=0
        if case==1:z+=100
        if case==2:z*=100
        if case==3:y=z.argmax(1)
        if case==4:z[:]=-30;z[np.arange(32),y]=30
        zz=z.astype('float64');m=zz.max(1);ce=m+np.log(np.exp(zz-m[:,None]).sum(1))-zz[np.arange(32),y]
        for mode,gamma in [('ce',0),('g1',1),('g2',2)]:
            ref=(1-np.exp(-ce))**gamma*ce
            got=proposal_loss(torch.from_numpy(z),torch.from_numpy(y),mode).numpy()
            assert np.isfinite(got).all() and np.max(abs(got-ref))<1e-4,(case,mode);count+=1
    Path(__file__).with_name('focal_loss_cpu_audit.json').write_text(json.dumps(dict(passed=True,cases=count))+'\n');print(count,'cases passed')
if __name__=='__main__':main()
