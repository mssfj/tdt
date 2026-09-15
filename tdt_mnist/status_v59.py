"""Read-only status for the unattended E23-E30 study."""
import json
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent/'results/e23-e30-v59-20260915'
complete=[];active=[];failed=[]
for out in sorted((ROOT/'runs').glob('*')):
 if not out.is_dir():continue
 if (out/'summary.json').exists():
  s=json.loads((out/'summary.json').read_text());complete.append(((out/'summary.json').stat().st_mtime,out.name,s['best_validation']['accuracy'],s['best_validation']['loss']))
 else:
  c=json.loads((out/'config.json').read_text())
  p=json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else {}
  log=ROOT/f'{out.name}.log'
  if log.exists() and 'Traceback (most recent call last)' in log.read_text():failed.append(out.name)
  active.append(dict(id=out.name,**{k:p[k] for k in ['step','val_accuracy','val_loss','seconds'] if k in p}))
print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),completed=len(complete),active=active,failed=failed,finished=(ROOT/'FINISHED.json').exists(),publication_ready=(ROOT/'PUBLICATION_READY.json').exists(),latest_completed=[r[1:] for r in sorted(complete)[-3:]])),flush=True)
