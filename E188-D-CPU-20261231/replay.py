"""Read-only evidence, CPU only. Execute from this folder with assertions."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
import sys, hashlib, io, tarfile, json, csv, platform
from pathlib import Path
if not __debug__: raise RuntimeError('assertions required')
root=Path(__file__).resolve().parent
old=root.parent/'E188-convergence-20261231'
src=root.parent/'tdt_mnist'
arc='e188-g0-failed-69083948.tar.gz'
folder=Path(sys.argv[1]) if len(sys.argv)>1 else old/'results/g0-failed-69083948'
dest=Path(sys.argv[2]) if len(sys.argv)>2 else Path('results')
dest.mkdir(exist_ok=False)
def save(name,a):
    (dest/name).write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')
def sha(x):return hashlib.sha256(x).hexdigest()
expected={f:h for h,f in (r.split() for r in (folder/(arc+'.sha256')).read_text().splitlines() if r.strip())}
archive=(folder/arc).read_bytes()
assert sha(archive)==expected[arc]=='29e8a631c018f7419caaad241997cb3a8bfc0176c0c5115d99cc22057f877ff5'
files={}
with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz') as tf:
    for member in tf:
        assert member.isfile() and member.name not in files and member.size<10000000
        files[member.name]=tf.extractfile(member).read()
        assert sha(files[member.name])==expected[member.name]
assert set(files)==set(expected)-{arc}
machine=json.loads(files['machine.json'])
paths={p.name:p for p in [*old.glob('*.py'),old/'proof/cpu.json',old/'PROTOCOL.md',src/'experiment_v59.py',src/'activation_quantization.py',src/'residual_followup_models.py',src/'v7/model.py']}
actual={n:sha(p.read_bytes()) for n,p in paths.items()}
assert actual==machine['files']
idfile=old/'proof/pilot_ids.npy'
assert sha(idfile.read_bytes())=='3e170729c912b32f0a5397d897c87582c527d4c4fb7da16ad695a206b70cbc16'
save('verified.json',dict(archive=expected,source=actual,pilot=sha(idfile.read_bytes())))
print('verified archive,',len(files),'members,',len(actual),'source/proof hashes, pilot list')
sys.path.insert(0,str(src))
import torch, numpy as np
import torch.nn.functional as F
import experiment_v59 as ref
from v7.model import Network
ref.setup(0)
assert not torch.cuda.is_initialized() and torch.get_num_threads()==1
proof=json.loads(paths['cpu.json'].read_bytes())
save('environment.json',dict(past_proof=proof['torch'],proof_numpy_reported='2.3.5',
     host={k:machine[k] for k in ('torch','numpy','driver','cuda','name')},
     now=dict(torch=str(torch.__version__),numpy=np.__version__,python=sys.version,platform=platform.platform(),
              config=torch.__config__.show(),threads=torch.get_num_threads())))
saved=torch.load(io.BytesIO(files['all6-mismatch.pt']),map_location='cpu',weights_only=True)
assert set(saved)=={'cpu','recheck','device','edge'} and tuple(saved.pop('edge'))==(0,0,2,0)
assert all(t.shape==(256,10) and t.dtype==torch.float32 and torch.isfinite(t).all() for t in saved.values())
inputs=[src/'data/MNIST/raw'/f'train-{n}-ubyte' for n in ('images-idx3','labels-idx1')]
assert [sha(p.read_bytes()) for p in inputs]==proof['sha']
images=np.fromfile(inputs[0],dtype=np.uint8,offset=16).reshape(60000,28,28)
def digest(a):return sha(a.tobytes(order='C'))
def trace(x,c,s,name,cache):
    mats=ref.matrices(c,s)
    def put(k,v):cache[name+'_'+k]=v.contiguous().numpy().copy()
    def norm(h,l):
        put(f'L{l:02}_preRMS',h)
        n=h/torch.sqrt(h.square().mean(-1,keepdim=True)+1e-8)
        put(f'L{l:02}_postRMS',n)
        return n
    def lin(h,l):
        maximum=h.abs().amax(-1,keepdim=True)
        scale=torch.where(maximum>0,(maximum/127).clamp_min(torch.finfo(torch.float32).tiny),torch.ones_like(maximum))
        t=h/scale
        code=torch.round(t).clamp(-127,127).to(torch.int8)
        q=code.to(torch.float32)*scale
        out=F.linear(q,mats[l])
        for k,v in [('matrix',mats[l]),('preA8',h),('scale',scale),('t',t),('code',code),('q',q),
                    ('distance',((t-t.round()).abs()-.5).abs()),('linear',out)]:
            put(f'L{l:02}_'+k,v)
        return out
    h=lin(x,0)
    for b in range(7):
        l=2*b+1
        put(f'L{l:02}_residual',h)
        h=h+.5*lin(F.relu(lin(norm(h,l),l)),l+1)
        put(f'L{l+1:02}_merge',h)
    out=lin(norm(h,15),15)
    net=Network([c[ref.OFF[i]:ref.OFF[i+1]].view(shape) for i,shape in enumerate(ref.SHAPES)],s)
    oracle=net.forward(x,trace=True)
    ok=torch.equal(out,ref.forward(x,mats,.5)) and torch.equal(out,oracle['logits'])
    for k,key in [('q','inputs'),('scale','a8scale'),('code','a8'),('linear','outputs'),('preA8','prequant')]:
        for i,v in enumerate(oracle[key]):
            ok &= np.array_equal(cache[f'{name}_L{i:02}_'+k],v.numpy())
    return out,ok,net.digest()
def run():
    seq=torch.randperm(60000,generator=torch.Generator().manual_seed(5900)).numpy()[5000:55000]
    assert digest(seq)==proof['ids']['train']
    order=np.random.default_rng(1880000).permutation(seq)
    assert np.array_equal(order,np.load(idfile,allow_pickle=False)) and digest(order[5000:])==proof['ids']['pilot']
    ids=order[5000:5256]
    pooled=F.adaptive_avg_pool2d(torch.from_numpy(images[ids]).float().unsqueeze(1)/255,(9,10))
    x=((pooled-.1307)/.3081).flatten(1)
    c,s=ref.initial(0);m=c.clone()
    assert int(m[2])==-1 and c.numel()==99954
    m[2]=0
    cache=dict(ids=ids,x=x.numpy(),initial=c.numpy(),modified=m.numpy(),scales=s.numpy())
    a,ok1,d1=trace(x,c,s,'base',cache)
    b,ok2,d2=trace(x,m,s,'edit',cache)
    assert d1==proof['initial']['0']
    assert all(np.isfinite(v).all() for v in cache.values())
    return ids,cache,b,dict(oracle=ok1 and ok2,base=d1,edit=d2,hashes={k:digest(v) for k,v in cache.items()})
def write_tensors(cache,prefix):
    for block in range(4):
        part={k:v for k,v in cache.items() if (int(k[6:8])//4 if k.startswith(('base_L','edit_L')) else 0)==block}
        path=dest/f'{prefix}{block}.npz'
        np.savez_compressed(path,**part)
        with np.load(path,allow_pickle=False) as check:
            assert set(check.files)==set(part) and all(digest(check[k])==digest(v) for k,v in part.items())
def compare(a,b):
    err=(a-b).abs()
    bad=~torch.isclose(a,b,atol=2e-5,rtol=2e-5)
    rel=torch.where(err==0,0.,err/b.abs())
    def largest(z):
        j=int(z.argmax())
        return [float(z.max()) if torch.isfinite(z.max()) else 'inf',list(divmod(j,10))]
    return dict(bitwise=digest(a.numpy())==digest(b.numpy()),different=int((a!=b).sum()),violations=int(bad.sum()),
        rows=int(bad.any(1).sum()),abs=largest(err),relative=largest(rel)),bad,err
runs=[]
for rep in range(3):
    ids,cache,current,info=run()
    runs.append(info)
    if rep==0 or info!=runs[0]:write_tensors(cache,f'trace{rep}_')
    if rep==0:first=cache; replay=current
    print('repeat',rep+1,info['oracle'],digest(current.numpy()),info==runs[0])
save('repeats.json',runs)
saved['replay']=replay
pairs={}
for a,b in [('device','cpu'),('device','recheck'),('recheck','cpu'),('replay','cpu'),('replay','recheck'),('device','replay')]:
    pairs[a+'_'+b]=compare(saved[a],saved[b])[0]
np.savez_compressed(dest/'logits.npz',**{k:v.numpy() for k,v in saved.items()})
summary,bad,err=compare(saved['device'],saved['cpu'])
print('comparisons',pairs)
flag=bad.any(1).numpy()
stats={}
rows=[dict(row=i,original_id=int(ids[i]),violations=int(bad[i].sum()),columns=' '.join(map(str,np.flatnonzero(bad[i].numpy()))),
           max_abs=float(err[i].max()),max_column=int(err[i].argmax())) for i in range(256)]
for label in ('base','edit'):
    dist=[first[f'{label}_L{l:02}_distance'] for l in range(16)]
    layers=np.stack([d.min(1) for d in dist],1)
    val=layers.min(1).astype(float)
    stats[label]=dict(r=float(np.corrcoef(val,flag)[0,1]),median_bad=float(np.median(val[flag])),median_other=float(np.median(val[~flag])))
    for i,l in enumerate(layers.argmin(1)):
        u=dist[l][i].argmin()
        for k,v in [('min',val[i]),('layer',l),('unit',u),('t',first[f'{label}_L{l:02}_t'][i,u])]:
            rows[i][label+'_'+k]=v
for key,subset in [('samples',rows),('violations',[r for r in rows if r['violations']])]:
    with (dest/(key+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(subset)
checks=dict(old=summary['violations']==246 and summary['abs']==[.028553366661071777,[22,6]] and summary['relative']==[2.998074531555176,[46,3]],
    replay=all(pairs[k]['bitwise'] for k in ('replay_cpu','replay_recheck','recheck_cpu')),
    repeats=runs[0]==runs[1]==runs[2],oracle=all(r['oracle'] for r in runs))
save('results.json',dict(checks=checks,pairs=pairs,stats=stats,logits={k:digest(v.numpy()) for k,v in saved.items()},
                          ids=ids[flag].tolist(),diagnosis='reproduced' if all(checks.values()) else 'HOLD',cause='HOLD'))
print(checks,stats,ids[flag].tolist())
assert not torch.cuda.is_initialized()
if not all(checks.values()):sys.exit('HOLD')
