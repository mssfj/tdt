from pathlib import Path
import json,hashlib,sys
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def verify(root):
    read=lambda f:json.loads((root/f).read_bytes())
    st=read('status.json')
    assert st['report']==sha(root/'report.json')
    frozen=read('frozen.json')
    for name,digest in frozen['files'].items():
        assert (root/name).resolve().is_relative_to(root.resolve())
        assert sha(root/name)==digest,name
    smoke=read('environment.json')['smoke']
    assert len(frozen['results'])==(4 if smoke else 24)
    for row in frozen['results']:
        path=root/f"{row['seed']}-{row['branch']}"
        assert (path/'audit.npz').is_file() and (path/'Q.json').is_file()
    print(st['status'],len(frozen['files']),'frozen hashes verified')
if __name__=='__main__':
    if not __debug__:raise ValueError()
    verify(Path(sys.argv[1]))
