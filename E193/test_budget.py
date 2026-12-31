"""Exercise the actual cost-limited path with a synthetic 1 second per trial clock."""
import engine,run,tempfile,itertools
from unittest.mock import patch
from pathlib import Path
from guard import need
with tempfile.TemporaryDirectory() as t,patch.object(run,'N',16),patch.object(run,'SWITCH',16),patch.object(engine,'SWITCH',16),patch.object(engine,'clock',itertools.count().__next__):
    root=Path(t)
    ids,_=engine.plan(root)
    data=engine.dataset(ids,'cpu')
    for p in ['R0','S']:
        d=root/('193198-'+p)
        r=run.trajectory(ids,data,'cpu',193198,p,65,True,root,run.Local(),False)
        assert r['steps']==64 and r['discarded_probe']==2 and r['shared']==(16 if p=='S' else 0)
        assert [run.load(d/f'f{k}.pt')['cost'] for k in run.FRACTIONS]==[0,16,32,48,64]
        run.audit(d,r,False)
    try:run.trajectory(ids,data,'cpu',193197,'R0',18,False,root,run.Local(),False)
    except RuntimeError as e:assert 'cycle or 30N' in str(e)
    else:raise AssertionError()
print('PASS synthetic clock 64/65, rollback, thresholds, prefix and rejection 16/18')
