import json
import numpy as np
import torch
from experiment_v59 import OFF,dump
from audit_v60_e77 import audit as sensitivity_audit
from audit_direct_variable_count import audit as direct_audit

@torch.no_grad()
def audit(engines,select,guard,c,s,x,y,batch,full,out):
    if not hasattr(engines[0],'sensitivity'):
        return sensitivity_audit(engines,select,guard,c,s,x,y,batch,False,out)
    sp=out/'sensitivity';dp=out/'direct';sp.mkdir();dp.mkdir()
    sensitivity_audit([e.sensitivity for e in engines],select,guard,c,s,x,y,batch,False,sp)
    direct_audit([e.direct for e in engines],select,guard,c,s,x,y,batch,False,dp)
    records=[];rng=np.random.default_rng(931000)
    for l,e in enumerate(engines):
        targets=e.propose(c,s,x[:batch],y[:batch],rng).clone()
        m=e.sensitivity;score=((m.first/(1-.9**m.t))/((m.second/(1-.99**m.t)).sqrt()+1e-8)).cpu().numpy()
        base=c[OFF[l]:OFF[l+1]];bs=base.cpu().numpy()
        costs=[min(-g if b>-1 else np.inf,g if b<1 else np.inf) for b,g in zip(bs,score)]
        expected=sorted(range(len(bs)),key=lambda j:(costs[j],j))[:e.count]
        assert e.direct.indices.cpu().tolist()==expected
        eager,dif=e.direct.run();assert torch.equal(eager,targets)
        dif=dif.clone();e.direct.graph.replay();assert torch.equal(e.direct.gradient,dif)
        for k,z in zip([0,1,2,4,8,16,32],targets):
            assert bool((z.abs()<=1).all()) and bool(((z-base).abs()<=1).all()) and int((z!=base).sum())<=k
        m.reset_statistics();records.append(dict(layer=l,shortlist_exact=True,guided_eager_graph_exact=True))
    sa=json.loads((sp/'audit.json').read_text())
    dump(out/'audit.json',dict(passed=True,scalar_finite_difference=sa['scalar_finite_difference'],guided=records,direct_scalar_audit='direct/audit.json',separate_graph_pools=True))
