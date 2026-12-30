"""P-only CPU feature reconstruction, no A reads."""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=['../E171-order-20261230','../E169-selection-20261230','../tdt_mnist']
import run as prev
from worker import cli,parent,torch
import numpy as np
from pathlib import Path

def alternate(net,x,l):
    def q(z):
        a=z.abs().max(1,keepdim=True).values
        scale=torch.where(a==0,1.,(a/127).clamp_min(torch.finfo(torch.float32).tiny))
        return (z/scale).round().clip(-127,127)*scale
    w=[c.float()*s for c,s in zip(net.codes,net.scales)]
    h=q(x)@w[0].T
    for i in range(1,l+1,2):
        a=q(h/torch.sqrt((h*h).mean(1,keepdim=True)+1e-8))
        if i==l: return a
        h=h+0.5*(q((a@w[i].T).clamp_min(0))@w[i+1].T)

def main():
    cli.configure()
    hashes=prev.source()
    raw=Path('../tdt_mnist/data/MNIST/raw/train-images-idx3-ubyte')
    prev.check(prev.sha(raw)=='ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db','images')
    data=np.memmap(raw,mode='r',dtype='u1',offset=16,shape=(60000,28,28))
    old=prev.read(prev.OLD/'activity.json')['units']
    out={}
    for u in prev.UNITS:
        p=prev.ROOT/u/'frozen.json'
        prev.check(prev.sha(p)==hashes[u]['frozen.json'],'P')
        f=prev.read(p)
        stage,_,l=f['item']
        net,_=parent(stage,0,'cpu')
        prev.check(net.digest()==f['parent'],'digest')
        x=torch.tensor(data[f['P']]).float().unsqueeze(1)/255
        x=((torch.nn.functional.adaptive_avg_pool2d(x,(9,10))-.1307)/.3081).flatten(1)
        a=net.forward(x,trace=True)['inputs'][l]
        prev.check(a.dtype==torch.float32 and a.shape==(256,81) and torch.equal(a,alternate(net,x,l))
                   and torch.equal(a,net.forward(x,trace=True)['inputs'][l]),'CPU mismatch')
        counts=(a!=0).sum(0).tolist()
        vals=[counts[e[2]] for e in f['edges']]
        prev.check(vals==old[u]['counts'],'E170 counts')
        order=list(dict.fromkeys(f['order'][:64]+sorted(range(256),key=lambda i:-vals[i])))[:128]
        stored=f['subsets']['active']
        out[u]=dict(count=counts,ma=a.double().abs().mean(0).tolist(),parent=net.digest(),
                    diff_positions=sum(i!=j for i,j in zip(order,stored)),cpu_only=len(set(order)-set(stored)))
        print(u,'CPU repeated and alternate exact, E170 exact, GPU order and membership differences',
              out[u]['diff_positions'],out[u]['cpu_only'])
    prev.dump('features.json',dict(torch=str(torch.__version__),numpy=np.__version__,raw=prev.sha(raw),units=out))
if __name__=='__main__': main()
