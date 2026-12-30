from steps import *
import steps
a=np.arange(4)
assert choices(a,np.array([0,0,0,-1]),np.array([1,0,0,2]),np.array([3,2,2,9]))==[0,256,1]
assert choices(a,np.array([0,1,1,-1]),np.array([0,1,0,1]),np.array([1,-1,-2,9]))==[1,1,1]
assert choices(a,a*0,a,a*0)==[256]*3
w=np.zeros((8,90),dtype=int)
w[0]=1
e,r=draw(w,1,42)
assert len(e)==256 and sum(r['deficit'][0])==14
assert len(draw(w*0+1,1,42)[0])==0
steps.prepare=lambda ids:(torch.randn(256,90,generator=torch.Generator().manual_seed(int(ids[0]))),torch.arange(256)%10)
ids=np.arange(256)
for i in range(3):
    runs={}
    for k in range(3):
        net=p.parent(5000,'initial',1)[0]
        copy=p.parent(5000,'initial',1)[0]
        row=step(net,0,i,ids,k)
        runs[names[k]]=dict(steps=[row])
        edges=row['edges']
        assert len(edges)==256 and len(set(edges[a][:3] for a in row['pick']))==16
        x,y=steps.prepare(ids)
        assert proxy(copy,[1,7,13][i],x,y,dict(edges=edges,receivers=row['vs']),ids)[0].tolist()==row['pick']
        n=np.zeros(256);g=n.copy()
        n[row['pick']]=row['counts'];g[row['pick']]=row['gain']
        assert decision(np.array(row['pick']),n,g)==row['virtual'][0]
        for win in row['virtual']:
            with copy.changed([edges[win]] if win<256 else []):
                if win==row['win']: assert copy.digest()==row['after']
            assert copy.digest()==row['before']
        advance(copy,row)
        row.update(within=True)
    diagnostic(runs)
print('PASS synthetic three layers, E179 proxy, Base parity, gate fallback, tie, shortage, shared prefix, restore and replay')
