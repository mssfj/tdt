import csv,json,time
from pathlib import Path
import numpy as np
import torch
from experiment_v59 import HERE,OFF,checkpoint,dump
from experiment_v59 import setup,datasets
from experiment_v60_e40 import sha
from activation_evaluator import evaluate_activation
from full_training_evaluator import FullTrainingEvaluator
from audit_full_training import audit_full
ROOT=HERE/'results/e53r2-v60-20260920'
def candidates(base,anchor,peer):
    summed=anchor+peer
    result=torch.stack([base,anchor,torch.where(summed.abs()==2,summed.sign(),torch.zeros_like(summed)),summed.sign(),peer])
    assert result.dtype==torch.int8 and bool((result.abs()<=1).all())
    return result
@torch.no_grad()
def main():
    assert not ROOT.exists();ROOT.mkdir(parents=True);(ROOT/'sources').mkdir()
    paths=[Path(__file__),HERE/'E53R2_TERNARY_CONSOLIDATION_PROTOCOL.md',HERE/'full_training_evaluator.py',HERE/'audit_full_training.py',HERE/'activation_evaluator.py',HERE/'forward_coordinate_engine_v2.py',HERE/'experiment_v59.py']
    for p in paths:(ROOT/'sources'/p.name).write_bytes(p.read_bytes())
    setup();start=time.perf_counter();data=datasets();x,y=data[0];parent=HERE/'results/e48-v60-20260920/trajectories/s0';a=torch.load(parent/'best.pt',map_location='cpu',weights_only=False);b=torch.load(parent/'last.pt',map_location='cpu',weights_only=False);assert torch.equal(a['scales'],b['scales'])
    c,s=a['codes'].cuda(),a['scales'].cuda();anchor=c.clone();peer=b['codes'].cuda();ev=FullTrainingEvaluator(5);cfg=dict(experiment='E53R2',activation='silu',seed=0,parent_best_sha256=sha(parent/'best.pt'),parent_last_sha256=sha(parent/'last.pt'),test_evaluations=0)
    v=evaluate_activation(c,s,data[1],'silu');initial_v=v;best=v['loss'];checkpoint(ROOT/'initial.pt',c,s,cfg,0,validation=v);checkpoint(ROOT/'best.pt',c,s,cfg,0,validation=v)
    allix=np.arange(len(c));ts=candidates(c,anchor,peer).cpu().numpy();audit_full(ev,c,s,allix,ts,x,y,ROOT);prep=time.perf_counter()-start;start=time.perf_counter();rows=[];decisions=[];step=0
    for layer in [-1]+list(range(16)):
        step+=1;ix=allix if layer==-1 else np.arange(OFF[layer],OFF[layer+1]);targets=candidates(c[ix],anchor[ix],peer[ix]);losses=ev.full_losses(c,s,ix,targets.cpu().numpy(),x,y);which=int(losses.argmin());accepted=bool(losses[which]<losses[0]-1e-7)
        changes=int((targets[which]!=c[ix]).sum())
        if accepted:c[ix]=targets[which]
        decisions.append(dict(layer=layer,training_ce=losses.tolist(),selected=which,accepted=accepted,changes=changes if accepted else 0))
        if layer in [-1,3,7,11,15]:
            v=evaluate_activation(c,s,data[1],'silu')
            if v['loss']<best-1e-7:best=v['loss'];checkpoint(ROOT/'best.pt',c,s,cfg,step,validation=v)
            row=dict(layer=layer,seconds=time.perf_counter()-start,**v);rows.append(row);print('E53',row,flush=True)
    checkpoint(ROOT/'last.pt',c,s,cfg,step,validation=v);elapsed=time.perf_counter()-start
    ck=torch.load(ROOT/'best.pt',map_location='cpu',weights_only=False);bv=evaluate_activation(ck['codes'],ck['scales'],data[1],'silu');assert abs(bv['loss']-best)<1e-6
    promising=bv['accuracy']>initial_v['accuracy'] and bv['loss']<initial_v['loss'];summary=dict(status='complete',config=cfg,initial_validation=initial_v,best_validation=bv,final_validation=v,rows=rows,decisions=decisions,promising=promising,preparation_audit_seconds=prep,loop_seconds=elapsed,inherited_summary=json.loads((parent/'summary.json').read_text()),source_hashes={p.name:sha(p) for p in paths},test_evaluations=0)
    dump(ROOT/'summary.json',summary);print('E53 COMPLETE',bv,'promising',promising,flush=True)
if __name__=='__main__':main()
