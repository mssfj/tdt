from steps import *
import steps
steps.prepare=lambda ids:(torch.randn(256,90,generator=torch.Generator().manual_seed(int(ids[0]))),torch.arange(256)%10)
ids=np.arange(256)
w=np.zeros((8,90),dtype=int)
w[0]=1
e,r=draw(w,1,42,2)
assert len(e)==256 and sum(r['deficit'][0])==14 and max(r['allocation'][1])==32
assert len(draw(w*0,1,42,2)[0])==224
assert len(draw(w*0+1,1,42,0)[0])==0
assert decision(np.arange(16),np.zeros(256),np.zeros(256))==256
for i in range(3):
    for k in range(3):
        net=p.parent(5000,'initial',1)[0]
        copy=p.parent(5000,'initial',1)[0]
        row=step(net,0,i,ids,k,{})
        advance(copy,row)
        edges=row['edges']
        assert len(edges)==256 and len(set(edges[a][:3] for a in row['pick']))==16
        if k==0:
            core=edges[:224]
            x,y=steps.prepare(ids)
            assert proxy(p.parent(5000,'initial',1)[0],[1,7,13][i],x,y,dict(edges=edges,receivers=row['vs']),ids)[0].tolist()==row['pick']
        else:
            assert edges[:224]==core
            if k==1: assert sum(a[3] for a in edges[224:])==0 and len(row['reverse'])==32
            else:
                net=p.parent(5000,'initial',1)[0]
                a=edges[224]; l,v,u,sign=a
                assert net.codes[l][v,u]==-sign
                net.commit([a]);assert net.codes[l][v,u]==0
                net.commit([(l,v,u,-sign)]);assert net.codes[l][v,u]==-sign
print('PASS synthetic three layers, core, balance, dedup, shortages, reallocation, parity with E179 proxy, deletion/reopen, digest replay, exact tie')
