from steps import *
assert offsets(2,0)==[0,256] and offsets(2,1)==[256,0] and offsets(1,1)==[512,768]
assert offsets(0,95)==[24320]*2
# Synthetic input only
import steps
steps.prepare=lambda ids:(torch.randn(256,90,generator=torch.Generator().manual_seed(int(ids[0]))),torch.arange(256)%10)
net=p.parent(5000,'initial',1)[0]
pair=np.arange(512).reshape(2,256)
orig=net.digest()
for i in [0,24,48]:
    a=forks(net,0,i,pair)
    assert net.digest()==orig
    for r in a.values():
        copy=p.parent(5000,'initial',1)[0]
        advance(copy,r)
assert decision(np.arange(16),np.zeros(256),np.zeros(256))==256
r=step(net,0,0,*pair,False)
assert r['after']==net.digest()
print('OK schedule, fork pools, submissions, rollback and commit parity, rejection tie')
