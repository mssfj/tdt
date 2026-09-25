"""Restore byte-identical experiment ZIPs from checked-in chunks."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for archive in json.loads((root / 'manifest.json').read_text()):
    target = root.parent / archive['file']
    if target.exists():
        with target.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest == archive['sha256']:
            print('Already verified:', target.name)
            continue
        raise RuntimeError(f'Existing archive differs; preserve or move it first: {target}')
    temporary = target.with_suffix(target.suffix + '.restoring')
    total = hashlib.sha256()
    with temporary.open('wb') as output:
        for part in archive['parts']:
            data = (root / part['file']).read_bytes()
            assert len(data) == part['bytes']
            assert hashlib.sha256(data).hexdigest() == part['sha256']
            output.write(data)
            total.update(data)
    assert temporary.stat().st_size == archive['bytes']
    assert total.hexdigest() == archive['sha256']
    temporary.replace(target)
    print('Restored and verified:', target.name)
