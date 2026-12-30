import numpy as np
from report import load,read,h,Path,zipfile
gate=read('gate.json')
loss=np.load('loss.npz')
data=load(Path('split.gz').read_bytes())
assert len(set(data['B'].flat))==14336
with zipfile.ZipFile('audit.zip') as z:
    for j in range(42):
        raw=z.read(f'a{j:02}.gz')
        assert h(raw)==gate['hashes'][str(j)]
        s=load(Path(f'u{j:02}.gz').read_bytes())
        m=s['m']
        ix=sorted(range(256),key=lambda i:(abs(m[i]),data['P'][j//3,i]))[:64]
        assert np.array_equal(ix,s['b'])
        t=max(abs(m[ix]))
        assert t==s['t']
        for row,dm in [(0,s['db']),(7,s['actual'][:,ix])]:
            gain=(np.minimum(t,np.maximum(-t,m[ix]+dm))-m[ix]).sum(1)
            # NumPy reductions on a strided submatrix use the stored memory layout.
            assert np.allclose(gain,s['G' if row==0 else 'ga'][0],rtol=0,atol=1e-10)
        for key,d in [('P',s['d']),('B',load(raw)['d'])]:
            g=[int(np.count_nonzero(a>0))-int(np.count_nonzero(a<0)) for a in d]
            best=max(g)
            for i,ids in enumerate(s['ids'].tolist()):
                assert len(set(k//2 for k in ids))==16
                assert loss[key][j,i]==best-max(g[k] for k in ids)
v=loss['B'][:36].reshape(12,3,-1).sum(1)
n=sum(p[0]<=p[15:].mean() for p in v)
g=v.sum(0)
m,f,d=gate['initial']['ms']
ok=g[0]<=.85*g[15:].mean() and g[0]<=min(g[6],g[14]) and n>=8 and m<=.1*f and m<d
assert gate['gate']['state']==('GO' if ok else 'STOP')
print('OK 42 archive hashes, 42 boundary sets, 84 clipped score arrays, 85260 P/B losses, gate')
print('initial parent vetoes',[176005+i for i,p in enumerate(v) if p[0]>p[15:].mean()])
