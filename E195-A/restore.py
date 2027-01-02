import tarfile, hashlib,json,io
from pathlib import Path
m=json.load(open('hashes.json'))
def check(b,h):
    assert hashlib.sha256(b).hexdigest()==h
    return b
for f,h in m['outer'].items():
    b=check(Path('../'+f).read_bytes(),h)
    name=f.split('-')[2]+'-S.tar.gz'
    with tarfile.open(fileobj=io.BytesIO(b)) as t:
        inner=check(t.extractfile(name).read(),m['inner'][name])
    with tarfile.open(fileobj=io.BytesIO(inner)) as t:
        for p,d in m['pt'].items():
            if p.startswith(name[:8]):
                Path(p).parent.mkdir(exist_ok=True)
                Path(p).write_bytes(check(t.extractfile(p).read(),d))
assert len(m['pt'])==12
