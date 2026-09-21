from pathlib import Path
from collections import Counter
import json
from layer_update_schedule import layer_schedule
rows=[]
for mode in ['cyclic','head_interleave','reverse']:
    s=layer_schedule(mode);counts=Counter(s)
    assert set(s)==set(range(16))
    assert all(counts[i]==1 for i in range(15)) and counts[15]==(15 if mode=='head_interleave' else 1)
    if mode=='cyclic':assert s==list(range(16))
    if mode=='reverse':assert s==list(range(15,-1,-1))
    if mode=='head_interleave':assert s[::2]==list(range(15)) and s[1::2]==[15]*15
    assert [s[i%len(s)] for i in range(2*len(s))]==s+s
    rows.append(dict(mode=mode,schedule=s,counts=dict(counts),passed=True))
result=dict(passed=True,rows=rows)
(Path(__file__).parent/'layer_schedule_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
