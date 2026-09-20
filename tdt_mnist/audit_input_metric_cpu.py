"""Independent float64 NumPy checks of the damping operation; no GPU experiment."""
from pathlib import Path
import json
import numpy as np
import torch
from input_metric_moment_engine import correct_direction
@torch.no_grad()
def main():
    torch.set_num_threads(1);rng=np.random.default_rng(872000);rows=[]
    for case in ['correlated','rank_deficient','zero']:
        x=rng.standard_normal((24,9)).astype('float32')
        if case=='correlated':x[:,1]=x[:,0]+.001*x[:,1]
        if case=='rank_deficient':x[:,4:]=x[:,:5]
        if case=='zero':x[:]=0
        g=rng.standard_normal((5,9)).astype('float32')
        for damping in [.1,1.]:
            z,H,info=correct_direction(torch.from_numpy(g),torch.from_numpy(x),damping)
            C=x.astype('float64').T@x.astype('float64')/len(x);mu=max(np.diag(C).mean(),1e-6);refH=C+np.eye(9)*damping*mu
            ref=np.linalg.solve(refH,g.astype('float64').T).T
            rel=float(np.linalg.norm(z.numpy()-ref)/max(np.linalg.norm(ref),1e-12))
            residual=float(torch.linalg.vector_norm(z@H-torch.from_numpy(g))/torch.linalg.vector_norm(torch.from_numpy(g)))
            assert int(info)==0 and rel<1e-4 and residual<1e-4
            assert float((z*torch.from_numpy(g)).sum())>0
            rows.append(dict(case=case,damping=damping,relative_error=rel,residual=residual))
    out=Path(__file__).resolve().parent/'input_metric_cpu_audit.json';out.write_text(json.dumps(dict(passed=True,rows=rows,gpu_training_started=False),indent=2)+'\n');print(out)
if __name__=='__main__':main()
