from pathlib import Path
import hashlib,tarfile,json
def verify(p):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p)]
hashes={k:v for f in ('outer','inner','payload') for v,k in [line.split() for line in Path(f+'.sha256').read_text().splitlines() if line.strip()]}
src=Path('outer/E194-source.tar.gz');verify(src)
with tarfile.open(src) as t:t.extractall(filter='data')
files=set(json.loads(Path('work/expected.json').read_text()))
for p in sorted(Path('outer').glob('*.tar')):
    verify(p)
    with tarfile.open(p) as t:
        for n in ['194001-F','194002-F','194003-F','preflight','audit']:
            name=n+'.tar.gz'
            if name not in t.getnames():continue
            for f in [name,name+'.sha256']:
                t.extract(f,'inner',filter='data');verify(Path('inner')/f)
            a=Path('inner')/name
            assert Path(str(a)+'.sha256').read_text().split()==[hashes[str(a)],name]
            with tarfile.open(a) as u:
                for m in u:
                    q=Path('verified')/m.name
                    if str(q) in files:
                        u.extract(m,'verified',filter='data');verify(q)
assert len(list(Path('verified').rglob('*.*')))==8
print('PASS archives')

