import json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,setup,datasets,matrices,dump
from experiment_v60_e40 import sha
from forward_coordinate_engine_v2 import model_forward
from activation_calibration_v60_fine import KINDS,forward,CalibrationEvaluator,evaluate
ROOT=HERE/'results/e55-v60-20260920'
@torch.no_grad()
def main():
    assert not ROOT.exists();ROOT.mkdir(parents=True);(ROOT/'sources').mkdir()
    paths=[Path(__file__),HERE/'activation_calibration_v60_fine.py',HERE/'E55_FINE_CALIBRATION_PROTOCOL.md',HERE/'forward_coordinate_engine_v2.py',HERE/'experiment_v59.py',HERE/'activation_quantization.py']
    for p in paths:(ROOT/'sources'/p.name).write_bytes(p.read_bytes())
    start=time.perf_counter();setup();data=datasets();parent=HERE/'results/e48-v60-20260920/trajectories/s0/best.pt';ck=torch.load(parent,map_location='cpu',weights_only=False);c,s=ck['codes'].cuda(),ck['scales'].cuda();m=matrices(c,s);x,y=data[0];ev=CalibrationEvaluator()
    assert torch.equal(forward(x[:256],m,'silu'),model_forward(x[:256],m,'silu'))
    for n in [8192,848]:
        ix=np.arange(n);ix=np.pad(ix,(0,ev.batch-n),mode='edge');ev.mask.fill_(1);ev.mask[n:]=0
        measured=ev.losses(c,s,None,None,x,y,np.tile(ix,(len(KINDS),1)))
        expected=np.array([float(F.cross_entropy(forward(x[ix],m,k)[:n],y[:n])) for k in KINDS]);assert np.max(abs(expected-measured))<1e-6
        eager=ev.run().clone();ev.graph.replay();assert torch.equal(eager,ev.output)
    torch.cuda.synchronize();prep=time.perf_counter()-start;start=time.perf_counter();losses=ev.all_losses(c,s,x,y);winner=int(losses.argmin());rows=[]
    for kind,loss in zip(KINDS,losses):rows.append(dict(activation=kind,training_ce=float(loss),validation=evaluate(c,s,data[1],kind)))
    torch.cuda.synchronize();elapsed=time.perf_counter()-start;base=rows[KINDS.index('silu')]['validation'];chosen=rows[winner]['validation']
    promising=chosen['accuracy']>base['accuracy'] and chosen['loss']<base['loss']
    result=dict(status='complete',rows=rows,selected_by_training_ce=KINDS[winner],promising=promising,parent_sha256=sha(parent),preparation_audit_seconds=prep,evaluation_seconds=elapsed,source_hashes={p.name:sha(p) for p in paths},test_evaluations=0)
    dump(ROOT/'summary.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
