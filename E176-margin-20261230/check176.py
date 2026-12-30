import numpy as np
from report import gate,rank
x=np.full((12,5),1000)
x[:,0]=850
assert gate(x)[0]=='PASS' and gate(x)[2]
x[0,0]=851
assert gate(x)[0]=='STOP'
x[0,0]=1001
x[1,0]=0
assert gate(x)[0]=='STOP' and not gate(x)[1]['parents']
assert gate(x[:11])[0]=='HOLD'
assert gate(x*0)[0]=='HOLD'
assert rank(np.zeros(256),np.zeros(256))==list(range(0,32,2))
print('OK gate threshold, parent veto, incomplete, denominator zero, ties')
