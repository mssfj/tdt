"""Verify frozen controls, ID inventory and audit totals independently of the report."""
from run175 import *
import hashlib
def verify():
    sub=unpack('choices.gz')
    P,A=map(lambda k:sub[k],('P','A'))
    pp,aa,old,history=split()
    check(np.array_equal(P,pp) and np.array_equal(A,aa),'ID replay')
    check(read('history.json')==history,'history')
    images=np.memmap('../tdt_mnist/data/MNIST/raw/train-images-idx3-ubyte',dtype='u1',offset=16,shape=(60000,784),mode='r')
    hashes=[hashlib.sha256(row).digest() for row in images]
    selected=set(P.flat)|set(A.flat)
    print('P/A unique IDs',len(selected),'unique raw images',len({hashes[i] for i in selected}))
    print('raw copies of A elsewhere in 60000',len({hashes[i] for i in A.flat}&{hashes[i] for i in set(range(60000))-set(A.flat)}))
    for key,hash_ in read('freeze.json')['hashes'].items():
        check(sha(key)==hash_,key)
    pred=unpack('pred.gz')
    preds=pred['d']
    losses=__import__('csv').DictReader(open('units.csv'))
    gate=read('gate.json')
    x,y=p.inputs(P)
    for j,(s,l) in enumerate(plan):
        r=read('rows.json')[j]
        net,_,meta=p.parent(s,'initial',l)
        check(meta==r['parent'] and meta['digest'] not in old,'parent')
        edges,vs=p.pool(net.codes[l].numpy(),l,1751000+10*j)
        check([list(e.tuple()) for e in edges]==r['edges'] and vs==r['receivers'],'pool')
        check(ties(preds[j],pred['gain'][j])==r['ties'],'ties')
        top,other,sh,un,stats,info=cross.propose(net,l,x[j//3],y[j//3],r,5000+j)
        check(np.array_equal(sub['ids'][j,4:],np.vstack([sh,un])),'random controls')
        check(np.array_equal(sub['ids'][j,:3],np.vstack([top,*other])),'Cross replay')
        for k,v in zip(('d','gain','delta','table'),info):
            check(np.array_equal(v,pred[k][j]),k)
        file=f'a{j:02}.gz'
        check(sha(file)==gate['hashes'][file],'audit')
        d=unpack(file)['d']
        g=(d==1).sum(1)-(d==-1).sum(1)
        v=g.max()-g[sub['ids'][j]].max(1)
        z=next(losses)
        check(np.allclose([float(z[k]) for k in arms],[*v[:4],v[4:1004].mean(),v[1004:].mean()]),'miss')
    print('All twelve parents/layers, pools, ties, uniform draws and audit losses verified.')
if __name__=='__main__': verify()
