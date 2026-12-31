"""Verified milestone bundles. No credentials or network client."""
import hashlib,os,tarfile,tempfile
from pathlib import Path

def sha(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()

def publish(out,label):
    dest=Path(os.environ.get('E193_BACKUP',str(out)+'-backup')).resolve()
    if dest.is_relative_to(out.resolve()):raise ValueError('backup inside research directory')
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    root=out if label in ('calibration','terminal') else out/label
    files=[p for p in root.iterdir() if p.is_file() and p.suffix in ('.pt','.json','.jsonl','.npz')]
    if label=='terminal':
        files=[p for p in files if p.name in ('status.json','forecast.json','report.json','frozen.json','early.json','calibration.json','gates.json','plan.json','environment.json')]
        files+=list(out.glob('budget-*.json'))+list(out.glob('*/*.npz'))+list(out.glob('*/Q.json'))
        if not (dest/'calibration.tar.gz.sha256').exists():
            files+=list(out.glob('*.pt'))+list(out.glob('*.jsonl'))
        for d in out.iterdir():
            if d.is_dir() and (d/'cycles.jsonl').exists() and not (dest/(d.name+'.tar.gz.sha256')).exists():
                files.extend(p for p in d.iterdir() if p.suffix in ('.pt','.json','.jsonl'))
    if not files or any(p.is_symlink() or not p.resolve().is_relative_to(out.resolve()) for p in files):
        raise ValueError('empty or unsafe milestone')
    path=dest/(label+'.tar.gz')
    if path.exists():raise FileExistsError(path)
    hashes={}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        bundle=Path(tmp)/path.name
        with tarfile.open(bundle,'w:gz',compresslevel=1) as archive:
            for p in sorted(files):
                name=str(p.relative_to(out))
                with p.open('rb') as f:hashes[name]=sha(f)
                archive.add(p,arcname=name,recursive=False)
        with tarfile.open(bundle,'r:gz') as archive:
            if {m.name:sha(archive.extractfile(m)) for m in archive}!=hashes:raise IOError('backup mismatch')
        with bundle.open('rb') as f:
            value=sha(f)
            os.fsync(f.fileno())
        receipt=Path(tmp)/(path.name+'.sha256')
        receipt.write_text(value+'  '+path.name+'\n')
        bundle.rename(path)
        receipt.rename(dest/receipt.name)
    print('backup',label,path.stat().st_size,value,flush=True)
