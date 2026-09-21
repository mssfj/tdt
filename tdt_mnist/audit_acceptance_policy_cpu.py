from pathlib import Path
import json
from acceptance_policy import accept_update
cases=[(-2.,-1.,[True,True,True]),(-2.,1.,[False,True,True]),(-2.,2.,[False,True,False]),(-2.,3.,[False,True,False]),(-2.,0.,[False,True,True]),(0.,-1.,[False,False,False]),(1.,-2.,[False,False,False])]
rows=[]
for sd,gd,expected in cases:
    actual=[accept_update(mode,sd,None if mode=='selection_only' else gd) for mode in ['guarded','selection_only','pooled']]
    assert actual==expected
    rows.append(dict(selection_delta=sd,guard_delta=gd,actual=actual))
result=dict(passed=True,cases=rows)
(Path(__file__).parent/'acceptance_policy_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
