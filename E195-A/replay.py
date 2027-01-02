from audit import *
a=json.load(open('A.json'))
q=json.load(open('Q.json'))
_,_,A,Q,_=split()
count=0
for ids,key in [(A,'a'),(Q,'q')]:
    x,y=data(ids)
    for r,v in zip(a,q):
        n,_=load(r['s'],r['f'])
        for j in set(r['choices']+[v['oracle']]):
            c=[w.clone() for w in n.codes]
            c[14][r['row'],r['cols']]=states[j]
            z=Network(c,n.scales).forward(x).double()
            loss=(z.logsumexp(1)-z[t.arange(len(y)),y]).mean().item()
            assert abs(loss-(r if key=='a' else v)[key][j])<1e-12
            count+=1
print('PASS full 16-layer CE (selected states and oracle)',count,time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
