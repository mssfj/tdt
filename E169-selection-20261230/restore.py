"""Read-only E157 partial restore, derived from E168 restore.py."""
import time
import sys
from common import HERE, PARENTS, save, read, sha
import json, hashlib, tarfile, io, zipfile, subprocess
from pathlib import Path

start=time.monotonic()
tmp=HERE/'parents'
tmp.mkdir(exist_ok=True)
doc=HERE.parent/'doc'
def verified(data,entry):
    if hashlib.sha256(data).hexdigest()!=entry['sha256']:
        raise ValueError('Wrong archive SHA256')
    return data

meta={"name":"results-e157-v60-20260927.tar.gz","bytes":900776,"sha256":"066c2b18c0834e683ec2b8b56507d3a966303311d056c3c943df1a37094bc5e5","files":[{"path":"tdt_mnist/results/e157-v60-20260927/archive_manifest.json","bytes":2562103,"sha256":"d8899ebc4b096b89b89dc8acd58da89330a5484f7262430ac0d173810fa50308"},{"path":"tdt_mnist/results/e157-v60-20260927/input_hashes.json","bytes":1668,"sha256":"2e7bd319fba8ceee18f247a1aa809c59141e2a8958dfa70c6df66056ff39e631"}]}
if not (tmp/'meta').exists():
    subprocess.run(['curl','--retry','2','--max-time','90','-fsSL','--max-filesize',str(meta['bytes']),'https://github.com/mssfj/tdt/releases/download/repository-data-20261007/'+meta['name'],'-o',str(tmp/'meta.download')],check=True)
    (tmp/'meta.download').replace(tmp/'meta')
tar=tarfile.open(fileobj=io.BytesIO(verified((tmp/'meta').read_bytes(),meta)))
entry=next(f for f in meta['files'] if f['path'].endswith('/archive_manifest.json'))
hashes=json.loads(verified(tar.extractfile(entry['path']).read(),entry))

source=next(f for f in meta['files'] if f['path'].endswith('/input_hashes.json'))
inputs=json.loads(verified(tar.extractfile(source['path']).read(),source))
available={Path(n).name:h for n,h in hashes.items() if '/inputs/' in n and n.endswith('.pt')}
if available!={n:f['sha256'] for n,f in inputs.items()} or any(available.get(n)!=h for n,h in PARENTS.items()):
    raise ValueError('Inconsistent parent manifests')
save(tmp/'inventory.json',dict(available=available,meta_sha=meta['sha256'],confirmation=False))
print('E157 inputs:',sorted(available),flush=True)
if '--inventory' in sys.argv:
    sys.exit(0)
if all((tmp/n).is_file() and sha(tmp/n)==h for n,h in PARENTS.items()):
    print('verified existing parents',time.monotonic()-start)
    sys.exit(0)

parts=doc/'experiment_archive_parts'
release=read(parts/'release-assets.json')
manifest=json.loads(verified((parts/'manifest.json').read_bytes(),dict(sha256=release['manifest_sha256'])))
a=manifest[19]
if 'E157' not in a['file']: raise ValueError('wrong archive')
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
                if bundle['parts'][i%20]!=p['file']: raise ValueError('wrong part')
                start=(50331648+1536)*(i%20)+1536
                size=p['bytes']
                print('part',i,size,flush=True)
                data=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','90','--max-filesize',str(size),'-r',f'{start}-{start+size-1}','https://github.com/mssfj/tdt/releases/download/experiment-archive-20261006/'+bundle['name']])
                self.cache[i]=verified(data,p)
            block=self.cache[i][k:k+end-self.pos]
            if not block: raise EOFError('missing block')
            self.pos+=len(block)
            out.append(block)
        return b''.join(out)
with zipfile.ZipFile(Partial()) as z:
    for name,h in hashes.items():
        if '/inputs/' in name and Path(name).name in PARENTS:
            data=verified(z.read(name),dict(sha256=h))
            dest=tmp/Path(name).name
            part=dest.with_suffix('.part')
            part.write_bytes(data)
            part.replace(dest)
            print(dest,h)
for n,h in PARENTS.items():
    if sha(tmp/n)!=h: raise ValueError(n)
save(tmp/'restore.json',dict(seconds=time.monotonic()-start,parents=PARENTS))
