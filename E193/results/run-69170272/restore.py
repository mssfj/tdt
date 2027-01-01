"""Python 3.12+. Run from a new directory with the 17 outer archives in outer/."""
import tarfile,hashlib,sys,json
from pathlib import Path
if not __debug__:raise ValueError()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def extract(src,dest):
    with tarfile.open(src) as t:
        for m in t:
            target=dest/m.name
            assert m.isfile() and not target.is_symlink() and target.resolve().is_relative_to(dest.resolve())
            if target.exists():
                assert hashlib.file_digest(t.extractfile(m),'sha256').hexdigest()==sha(target)
            else:t.extract(m,dest,filter='data')
outer=sorted(Path('outer').glob('E193-69170272-*-backup.tar'))
assert len(outer)==17
inner=Path('inner');raw=Path('raw')
inner.mkdir(exist_ok=True); raw.mkdir(exist_ok=True)
manifest={}
for p in outer:
    extract(p,inner)
    with tarfile.open(p) as t:names=t.getnames()
    manifest[p.name]=dict(bytes=p.stat().st_size,sha256=sha(p),members=names)
names=['calibration']+[f'{s}-{p}' for s in range(193001,193007) for p in ('R0','RA','RB','S')]+['terminal']
assert len(list(inner.iterdir()))==52
pairs={}
for name in names:
    p=inner/(name+'.tar.gz')
    side=inner/(p.name+'.sha256')
    assert side.read_text().split()==[sha(p),p.name]
    pairs[p.name]=dict(bytes=p.stat().st_size,sha256=sha(p),sidecar_sha256=sha(side))
    extract(p,raw)
Path('manifest.json').write_text(json.dumps(dict(outer=manifest,inner=pairs),indent=2)+'\n')
print('Verified',len(outer),len(pairs),sum(x['bytes'] for x in pairs.values()),flush=True)

