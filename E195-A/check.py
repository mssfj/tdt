from audit import *
a=json.load(open('A.json'))
q=json.load(open('Q.json'))
summary=json.load(open('summary.json'))
assert len(a)==len(q)==36
out=[]
for s in [193001,193002,193003]:
    part=[]
    for i,r in enumerate(a):
        if r['s']!=s:continue
        k=list(itertools.product([-1,0,1],repeat=4)).index(tuple(r['old']))
        def best(v):
            assert len(v)==81
            return min(range(81),key=lambda j:(v[j],j!=k,j))
        assert r['choices']==[k]+[best(v) for v in r['scores']]+[best(r['a'])]
        v=q[i]['q']
        assert best(v)==q[i]['oracle']
        part.append([[v[k]-v[j],r['a'][j]-min(r['a']),v[k]<v[j],k==j,k==j and v[k]>min(v),sec] for j,sec in zip(r['choices'],r['times'])])
    assert len(part)==12
    out.append(np.sum(part,axis=0)/12)
np.testing.assert_allclose(out,summary['values'])
m=sum(out)/3
np.testing.assert_allclose(m,summary['mean'])
for i in (2,4):
    ok= m[i,0]>max(0,m[i-1,0]) and sum(v[i,0]>0 for v in out)>=2 and sum(v[i,0]>v[i-1,0] for v in out)>=2 and m[i,0]*m[i-1,5]>=m[i-1,0]*m[i,5]
    assert ok==summary['gate'][methods[i]]
print('PASS',summary['gate'],m)
