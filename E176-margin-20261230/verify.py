"""Check audit archive and independently replay losses using Python sets and sums."""
import json,hashlib,zipfile,io,gzip
from pathlib import Path
import numpy as np
r=json.loads(Path('gate.json').read_bytes())
loss=np.load('loss.npy')
assert loss.shape==(42,2003)
def unpack(b):
    return np.load(io.BytesIO(gzip.decompress(b)))
with zipfile.ZipFile('audit.zip') as z:
    for j in range(42):
        f=f'a{j:02}.gz'
        raw=z.read(f)
        assert hashlib.sha256(raw).hexdigest()==r['audit_sha'][f]
        d=unpack(raw)['d']
        scores=[int(np.count_nonzero(a>0))-int(np.count_nonzero(a<0)) for a in d]
        ids=unpack(Path(f'sub{j//6}.gz').read_bytes())['ids'][j%6]
        rng=np.random.default_rng(1764001+2*j)
        optimum=max(scores)
        for i,picks in enumerate(ids.tolist()):
            assert len({k//2 for k in picks})==16
            if i>=1003:
                assert picks==(rng.choice(128,16,replace=False)*2+rng.integers(2,size=16)).tolist()
            assert loss[j,i]==optimum-max(scores[k] for k in picks)
totals=loss[:36].sum(axis=0)
m,c,f=totals[:3]
h,u=totals[3:1003].mean(),totals[1003:].mean()
assert list(r['initial']['loss'].values())==[m,c,f,h,u]
veto=[176005+i for i,p in enumerate(loss[:36].reshape(12,3,-1).sum(1)) if p[0]>p[1003:].mean()]
assert r['gate']==('HOLD' if not f else 'PASS' if m<min(h,u) and m*20<=17*f and not veto else 'STOP')
print('Verified 42 audit hashes, 84126 losses, 42000 uniform draws, totals and decision')
print('Above Uniform',veto)
for key in ['Cross','FairS','MarginShuffle','Uniform']:
    diffs=[p['loss']['Margin']-p['loss'][key] for p in list(r['parents'].values())[:12]]
    print(key,'win tie loss',sum(x<0 for x in diffs),diffs.count(0),sum(x>0 for x in diffs))
