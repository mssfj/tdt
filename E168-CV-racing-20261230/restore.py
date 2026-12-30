"""Selective E157 restore using the two pinned archive manifests."""
import json, hashlib, tarfile, io, zipfile, subprocess
from pathlib import Path
tmp=Path('/tmp/e168cp')
doc=Path('../doc')
def read(p): return json.loads(p.read_bytes())
def verified(data,entry):
    assert hashlib.sha256(data).hexdigest()==entry['sha256']
    return data
meta=next(a for a in read(doc/'repository_archive/manifest.json')['archives'] if a['id']=='results-e157-v60-20260927')
if not (tmp/'meta').exists():
    subprocess.run(['curl','-fsSL','--max-filesize',str(meta['bytes']),'https://github.com/mssfj/tdt/releases/download/repository-data-20261007/'+meta['name'],'-o',str(tmp/'meta')],check=True)
tar=tarfile.open(fileobj=io.BytesIO(verified((tmp/'meta').read_bytes(),meta)))
entry=next(f for f in meta['files'] if f['path'].endswith('/archive_manifest.json'))
hashes=json.loads(verified(tar.extractfile(entry['path']).read(),entry))
parts=doc/'experiment_archive_parts'
release=read(parts/'release-assets.json')
manifest=json.loads(verified((parts/'manifest.json').read_bytes(),dict(sha256=release['manifest_sha256'])))
a=manifest[19]
assert 'E157' in a['file']
class Partial(io.BytesIO):
    def __init__(self):
        self.cache={}
        self.pos=0
    def seek(self,n,whence=0):
        self.pos=[0,self.pos,a['bytes']][whence]+n
        return self.pos
    def tell(self): return self.pos
    def read(self,n=-1):
        end=min(a['bytes'],self.pos+n) if n>=0 else a['bytes']
        out=[]
        while self.pos<end:
            i,k=divmod(self.pos,50331648)
            if i not in self.cache:
                p=a['parts'][i]
                bundle=release['archives'][19]['bundles'][i//20]
                assert bundle['parts'][i%20]==p['file']
                start=(50331648+1536)*(i%20)+1536
                size=p['bytes']
                print('part',i,size,flush=True)
                data=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','90','--max-filesize',str(size),'-r',f'{start}-{start+size-1}','https://github.com/mssfj/tdt/releases/download/experiment-archive-20261006/'+bundle['name']])
                self.cache[i]=verified(data,p)
            block=self.cache[i][k:k+end-self.pos]
            assert block
            self.pos+=len(block)
            out.append(block)
        return b''.join(out)
with zipfile.ZipFile(Partial()) as z:
    for name,h in hashes.items():
        if '/inputs/' in name and name.endswith(('-middle.pt','-late.pt')):
            data=verified(z.read(name),dict(sha256=h))
            dest=tmp/Path(name).name
            if not dest.exists(): dest.write_bytes(data)
            verified(dest.read_bytes(),dict(sha256=h))
            print(dest,h)
