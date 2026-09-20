"""Read-only bounded status for the current research series."""
from pathlib import Path
import json
h=Path(__file__).resolve().parent
for eid in [66,67,'67r2']:
 r=h/f'results/e{eid}-v60-20260920';print(f'E{eid}')
 for branch in ['screen','trajectories']:
  for d in sorted((r/branch).glob('*')):
   p=d/'summary.json'
   if p.exists():
    s=json.loads(p.read_text());v=s['best_validation'];print(d.name,round(100*v['accuracy'],3),round(v['loss'],7),'CE-selected complete')
   elif (d/'progress.json').exists():
    s=json.loads((d/'progress.json').read_text());print(d.name,'latest observed',s)
 p=Path(f'/tmp/tdt-e{eid}.log')
 if p.exists():print('\n'.join(p.read_text().splitlines()[-3:]))
