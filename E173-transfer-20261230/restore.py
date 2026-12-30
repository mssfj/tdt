"""Use E169's verified E157 range reader in a separate directory."""
import sys,runpy,json
from pathlib import Path
sys.path.insert(0,'../E169-selection-20261230')
import common
common.HERE=Path.cwd()
common.PARENTS={k:v for k,v in json.loads(Path('../E168-CV-racing-20261230/manifest.json').read_text()).items()
                if k.startswith(('s1-','s2-')) and k.endswith('.pt')}
if len(common.PARENTS)!=4: raise ValueError('parent inventory')
runpy.run_path('../E169-selection-20261230/restore.py')
