from pathlib import Path
import hashlib,tarfile,json
out=Path('pub')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(folder):
    paths=sorted(p for p in Path(folder).iterdir() if p.is_file())
    text=''.join(f'{digest(p)}  {p}\n' for p in paths)
    assert (out/(folder+'.sha256')).read_text()==text
check('outer');check('inner')
seen=set();contents=[];raw=set()
for outer in sorted(Path('outer').glob('*.tar')):
    with tarfile.open(outer) as t:
        for f in t:
            assert f.isfile() and f.name not in seen
            seen.add(f.name)
            p=Path('inner')/f.name
            assert hashlib.sha256(t.extractfile(f).read()).hexdigest()==digest(p)
            contents.append([outer.name,f.name,f.size])
            if f.name.endswith('.tar.gz'):
                with tarfile.open(p) as u:
                    for a in u:
                        if a.isdir():continue
                        assert a.isfile() and a.name not in raw
                        raw.add(a.name)
                        dst=Path('verified')/a.name
                        assert hashlib.sha256(u.extractfile(a).read()).hexdigest()==digest(dst)
assert len(seen)==45 and len(contents)==45
rawtext=''.join(f'{digest(Path("verified")/k)}  verified/{k}\n' for k in sorted(raw))
(out/'payload.sha256').write_text(rawtext)
(out/'containers.csv').write_text('outer,member,bytes\n'+''.join(f'{a},{b},{c}\n' for a,b,c in contents))
print(len(raw),len(seen))

