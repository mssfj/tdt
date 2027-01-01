"""Verify SHA-256 of release assets or restored files using a trusted manifest."""
from pathlib import Path
import hashlib,json,sys
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base=Path(__file__).resolve().parent
if not __debug__:raise ValueError()
assets=json.loads((base/'manifest.json').read_bytes())
folder=Path(sys.argv[1])
for name,row in assets['outer'].items():
    path=folder/name
    assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],name
print('PASS 17 outer assets')
if len(sys.argv)>2:
    entries=json.loads((base/'restored.json').read_bytes())
    for name,row in entries.items():
        path=Path(sys.argv[2])/name
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],name
    print('PASS',len(entries),'restored files')

