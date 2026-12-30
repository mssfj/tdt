"""Shared constants and atomic evidence writes. No torch import."""
from pathlib import Path
import json, hashlib, os

HERE = Path(__file__).resolve().parent
ROOT = HERE/'results'
PARENTS = {"s0-late.pt":"0a3835af0b94c64d5535fe0108f57568b984522ae2f5b4c27144d1f621649cff","s0-middle.pt":"7faf01093689d29c2232038a75dc30e08e1d6cd2ba3f68e5a80d836f4335ae52"}
PLAN = [(s, 0, l) for s in ('initial','middle','late') for l in (15,1,7,13)]
BUDGET = {'explore':300, 'confirm':600}
BLOCKED = 'E157 lacks seed 3/4 middle and late inputs. E168 used both initial parents.'

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, obj):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        f.write(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def key(item):
    return '-'.join(map(str,item))

def sources():
    root = HERE.parent/'tdt_mnist'
    paths = list(HERE.glob('*.py')) + [HERE/'PROTOCOL.md'] + list((root/'v7').glob('*.py'))
    paths += [root/(s+'.py') for s in ('experiment_v59','experiment_v60','activation_quantization',
              'moment_vector_engine','forward_coordinate_engine_v2')]
    return {str(p.relative_to(HERE.parent)):sha(p) for p in sorted(paths)}
