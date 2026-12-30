"""Verify frozen proposals and audit totals using NumPy only."""
import gzip,numpy as np,io,json,hashlib
from pathlib import Path
def load(name):
    return np.load(io.BytesIO(gzip.decompress(Path(name).read_bytes())),allow_pickle=False)
for p,h in json.loads(Path('freeze.json').read_text())['hashes'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
ids=load('choices.gz')['ids']
d=load('pred.gz')
loss=np.load('loss.npy')
for i in range(18):
    order=np.lexsort((np.arange(256),-d['gain'][i],-d['d'][i].sum(1)))
    kept={}
    for k in order: kept.setdefault(k//2,k)
    assert list(kept.values())[:16]==list(ids[i,0])
    a=load(f'../E173-transfer-20261230/a{i:02}.gz')['d']
    v=(a==1).sum(1)-(a==-1).sum(1)
    np.testing.assert_array_equal(loss[i],v.max()-v[ids[i]].max(1))
print('Verified all 18 Cross rankings and all 36126 audit losses')
