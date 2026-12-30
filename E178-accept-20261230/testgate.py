import numpy as np
from report import gate
a=np.full((16,6),1000)
a[:,0]=850
t=np.array([[1,2,2],[10,3,3],[2,0,0]])
u=np.ones_like(a)
u[:,-1]=0
def check(): return gate(a,[u,u],t,[False,False])
assert check()['decision']=='GO'
a[0,0]+=1
assert check()['G1']=='STOP'
a[0,0]-=1
assert gate(a,[u*0,u],t,[False,False])['decision']=='STOP'
assert gate(a,[u,u],t,[True,False])['decision']=='HOLD'
assert gate(a*0,[u,u],t,[False,False])['G1']=='HOLD'
t[2,0]=1
assert check()['G1']=='STOP'
print('OK G1/G2 thresholds, speed, HOLD, no C rescue')
