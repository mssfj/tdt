import os,resource,sys,itertools
from collections import defaultdict
from time import process_time as cpu
if __name__=='__main__':resource.setrlimit(resource.RLIMIT_CPU,(1000,1001))
sys.path.insert(0,'src')
from core import *
root=Path(os.getenv('ROOT','/workspace/shared/e188-final-69089235/verified'))
files=sorted(Path('raw').glob('train-*'))
assert list(map(sha,files))==RAW
im=np.fromfile(files[0],np.uint8,offset=16).reshape(-1,28,28)
labels=np.fromfile(files[1],np.uint8,offset=8)
train=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
def write(name,obj):
    Path(name+'.json').write_text(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False))
def replay(s):
    p=root/'v2'/f'tdt{s}'
    final=read(p/'final.json')
    assert sha(p/'steps.jsonl')==final['log']
    net=state(s)
    stream=Stream(train,s)
    checks={}
    for f in ['initial','best','last']:
        q=torch.load(p/(f+'.pt'),map_location='cpu',weights_only=True)
        checks[q['i']]=(f,q)
    hist=[[] for _ in range(16)]
    modes=[False]*16
    exposure=np.zeros(60000,int)
    freq=Counter()
    seen={}
    snaps={}
    proof={}
    age=0
    diag=-1
    def checkpoint(i):
        if i in checks:
            f,q=checks[i]
            assert q['digest']==net.digest() and torch.equal(q['codes'],flat(net)) and torch.equal(q['scales'],net.scales)
            assert q['age']==age and q['diag']==diag
            assert q['last']==hist and q['edit']==modes and q['version']==net.version
            x,_=prepare(im,labels,train[:256])
            z=net.forward(x)
            assert torch.equal(z,state(s,codes=q['codes']).forward(x))
            proof[f]=[i,net.digest(),hashbuf(z.numpy().tobytes()),sha(p/(f+'.pt'))]
        if i in [7040,20416,21824,final['steps']-7040]:
            k=i//704
            snaps[s,k]=(flat(net),exposure.copy(),[unlock(int((w==0).sum()),hist[l],i,704,modes[l]) for l,w in enumerate(net.codes)])
            proof[k]=dict(version=net.version,age=age,diag=diag,digest=net.digest(),edit=modes.copy(),last=hist.copy(),effective=snaps[s,k][2],history=dict(freq),density=[float((w!=0).double().mean()) for w in net.codes])
    checkpoint(0)
    for i,line in enumerate(open(p/'steps.jsonl')):
        r=json.loads(line)
        l=r['l']
        assert i==r['i'] and l==stream.layer(i)
        zero=int((net.codes[l]==0).sum())
        if i>=21120:modes=[True]*16
        modes[l]=unlock(zero,hist[l],i,704,modes[l])
        assert modes[l]==r['edit'] and zero==r['zero']
        np.add.at(exposure,stream.batch(i),1)
        e=r['change']
        hist[l]=(hist[l]+[int(e is None)])[-200:]
        if e:
            _,v,u,t=e
            old=int(net.codes[l][v,u])
            assert old==r['old'] and e[0]==l and (modes[l] or old==0)
            freq[f'{l}/{old}>{t}']+=1
            if seen.get((l,v,u))==t:freq[f'{l}/undo']+=1
            seen[l,v,u]=old
            commit(net,e)
        age+=int(all(modes))
        if 'holdout' in r:diag=i//704
        checkpoint(i+1)
    assert i+1==final['steps'] and len(snaps)==4 and len(proof)==7
    write('proof'+str(s),proof)
    print('verified',s,cpu(),flush=True)
    return snaps

def metrics(z,z0,y):
    a=z.argmax(-1)==y
    b=z0.argmax(-1)==y
    return dict(d=int(a.sum()-b.sum()),wc=int((a&~b).sum()),cw=int((b&~a).sum()),
        g=float((margin(z,y).double()-margin(z0,y).double()).mean()),
        ce=float(F.cross_entropy(z.double(),y)-F.cross_entropy(z0.double(),y)))

if __name__=='__main__':
    for s,k in enumerate([40,107,110]):
        c,exp,_=replay(s)[s,k]
        np.savez(f'parent{s}.npz',codes=c.numpy(),exposure=exp)
    write('prep',dict(cpu=cpu(),torch=torch.__version__,numpy=np.__version__,train=hashbuf(train.tobytes()),raw=RAW))

