from pathlib import Path
import json,math
from decimal import Decimal,localcontext
import numpy as np
from stochastic_guard import accept_guard

def main():
    rng=np.random.default_rng(98000);checks=0
    for temp in [0.,.0001,.001]:
        for delta in [-.1,-1e-9,0.,1e-9,.0001,.001,.1,float('nan'),float('inf')]:
            for u in [0.,.01,.5,.999999]:
                with localcontext() as ctx:
                    ctx.prec=80
                    ref=bool(math.isfinite(delta) and (delta<0 or (temp>0 and Decimal.from_float(u)<(-Decimal.from_float(delta)/Decimal.from_float(temp)).exp())))
                assert accept_guard(delta,temp,u)==ref
                checks+=1
        for _ in range(1000):
            delta=float(rng.uniform(-.01,.01));u=float(rng.random())
            ref=delta<0 if temp==0 else u<math.exp(-max(delta,0)/temp)
            assert accept_guard(delta,temp,u)==ref;checks+=1
    result=dict(passed=True,independent_probability_oracle=True,cases=checks)
    (Path(__file__).parent/'stochastic_guard_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
