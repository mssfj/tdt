import gc
from pathlib import Path
import torch
from experiment_v59 import HERE,setup,datasets,initial,dump
from suffix_direct_engine_v3 import DirectEngine
from activation_evaluator import ActivationEvaluator
from audit_v60_e47 import audit
from experiment_v60_e40 import sha
ROOT=HERE/'results/e48-v60-20260920'
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'sources').mkdir(exist_ok=True)
    paths=[Path(__file__),HERE/'E48_FINAL_PROTOCOL.md',HERE/'suffix_direct_engine_v3.py',HERE/'forward_coordinate_engine_v2.py',HERE/'activation_evaluator.py',HERE/'audit_v60_e47.py',HERE/'experiment_v59.py',HERE/'activation_quantization.py']
    for p in paths:
        q=ROOT/'sources'/p.name
        if q.exists():assert q.read_bytes()==p.read_bytes()
        else:q.write_bytes(p.read_bytes())
    setup();data=datasets();x,y=data[0];c,s=initial(0);c,s=c.cuda(),s.cuda()
    for batch,full in [(128,False),(2048,True),(8192,True)]:
        pool=torch.cuda.graph_pool_handle();engines=[DirectEngine(l,batch=batch,full_state=full,pool=pool) for l in range(16)]
        select=ActivationEvaluator(7,batch,activation='silu');guard=ActivationEvaluator(2,batch,activation='silu');out=ROOT/'audits'/f'b{batch}';out.mkdir(parents=True,exist_ok=True)
        audit(engines,select,guard,c,s,x,y,batch,full,out)
        print('E48 audited',batch,'peak GB',torch.cuda.max_memory_allocated()/1e9,flush=True)
        del engines,select,guard;gc.collect();torch.cuda.empty_cache()
    dump(ROOT/'preflight.json',dict(passed=True,source_hashes={p.name:sha(p) for p in paths},test_evaluations=0))
if __name__=='__main__':main()
