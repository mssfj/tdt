from pathlib import Path
from decimal import Decimal,localcontext
import json
import numpy as np
from probabilistic_selection import choose_candidate

def main():
    rng=np.random.default_rng(101000);rows=[]
    for temp in [0.,.0001]:
        for a in [np.zeros(7),np.arange(7)*.0001,np.array([1.,0.,1.,2.,3.,4.,5.]),rng.normal(0,.001,7)]:
            for u in [0.,.01,.2,.6,.99,.999999]:
                if temp==0:expected=int(np.argmin(a))
                else:
                    with localcontext() as ctx:
                        ctx.prec=80;t=Decimal.from_float(temp);lo=min(a)
                        p=[(-(Decimal.from_float(float(v))-Decimal.from_float(float(lo)))/t).exp() for v in a];total=sum(p);cum=Decimal(0);expected=len(a)-1
                        for i,v in enumerate(p):
                            cum+=v/total
                            if Decimal.from_float(u)<cum:expected=i;break
                actual=choose_candidate(a,temp,u);assert actual==expected,(temp,a,u,actual,expected)
                assert choose_candidate(a+8,temp,u)==actual
            rows.append(dict(temperature=temp,passed=True))
    result=dict(passed=True,decimal_probability_oracle=True,shift_invariance=True,cases=len(rows)*6)
    (Path(__file__).parent/'probabilistic_selection_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
