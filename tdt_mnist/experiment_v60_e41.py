"""E41 confirmation: frozen E40 algorithm, additional initialization seeds."""
from pathlib import Path
import time,torch
import experiment_v60_e40 as e
from experiment_v59 import HERE,setup,datasets,dump,CandidateEvaluator
from experiment_v60 import sync
ROOT=HERE/'results/e41-v60-20260920'
@torch.no_grad()
def main():
    e.ROOT=ROOT;ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'FINISHED.json').exists():print('already complete');return
    paths=[Path(__file__),HERE/'E41_CONFIRMATION_PROTOCOL.md',HERE/'E40_ADAPTIVE_CARDINALITY_PROTOCOL.md',HERE/'experiment_v60_e40.py',HERE/'experiment_v59.py',HERE/'experiment_v60.py',HERE/'train_v60.py',HERE/'activation_quantization.py',HERE/'residual_followup_models.py']
    for p in paths:
        dest=ROOT/'sources'/p.name;dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:dest.write_bytes(p.read_bytes())
    setup();data=datasets();sync();start=time.perf_counter();engines=[e.NestedEngine(l) for l in range(16)];select=CandidateEvaluator(7,128,.5,sequential=True);guard=CandidateEvaluator(2,128,.5,sequential=True);sync()
    dump(ROOT/'manifest.json',dict(experiment='E41 confirmation',seeds=[3,4,5],methods=['baseline','adaptive'],seconds=120,ks=e.KS,torch=torch.__version__,gpu=torch.cuda.get_device_name(),graph_preparation_seconds=time.perf_counter()-start,source_hashes={p.name:e.sha(p) for p in paths},test_evaluations=0))
    for seed in [3,4,5]:
        e.audit(seed,data,engines,select,guard)
        for method in (['baseline','adaptive'] if seed%2==0 else ['adaptive','baseline']):e.train(seed,method,data,engines,select,guard)
    dump(ROOT/'FINISHED.json',dict(status='complete',experiment='E41 confirmation',runs=6,test_evaluations=0));print('E41 FINISHED',flush=True)
if __name__=='__main__':main()
