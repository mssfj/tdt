"""Restore only checked, regular payloads in a new directory (Python 3.12+)."""
import tarfile,hashlib,sys
from pathlib import Path
def restore(src,dest):
    dest.mkdir()
    for archive in sorted(src.glob('*.tar.gz')):
        side=Path(str(archive)+'.sha256')
        assert side.read_text().split()==[hashlib.sha256(archive.read_bytes()).hexdigest(),archive.name]
        with tarfile.open(archive) as t:
            for f in t:
                assert (f.isdir() or f.isfile()) and Path(f.name).parts[0]==archive.name[:-7] and '..' not in Path(f.name).parts
            t.extractall(dest,filter='data')
        for a in (archive,side):(dest/a.name).hardlink_to(a)
if __name__=='__main__':restore(*map(Path,sys.argv[1:]))
