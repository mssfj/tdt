import numpy as np
from report import gate,rho,rank
a=np.full((12,16),1000)
a[:,0]=850
assert gate(a,[1,10,2])['state']=='GO'
assert gate(a,[1,10,1])['state']=='STOP'
assert gate(a,[1,9,2])['state']=='STOP'
assert gate(a*0,[1,10,2])['state']=='HOLD'
a[0,0]+=1
assert gate(a,[1,10,2])['state']=='STOP'
a[0:5,0]=1001
a[5:,0]=0
assert gate(a,[1,10,2])['state']=='STOP'
assert rho(np.zeros(8),np.arange(8)) is None
assert rank(np.zeros(256),np.zeros(256))[0]==list(range(0,32,2))
print("OK gate boundaries, parent veto, zero, ties")
