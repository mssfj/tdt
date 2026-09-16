"""Read-only progress for the first TDT-v6.0 experimental stage."""
import json
from datetime import datetime,timezone
from pathlib import Path
r=Path(__file__).resolve().parent/'results/e31-e34-v60-20260916'
def read(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None
active=read(r/'active.json');progress=None
if active and 'id' in active:progress=read(r/'runs'/active['id']/'progress.json')
print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),diagnostic_units=len(list((r/'diagnostics').glob('*.json'))),e34_completed=len(list((r/'runs').glob('*/summary.json'))),e34_expected=9,active=active,progress=progress,failed=read(r/'FAILED.json'),publication_ready=(r/'E34-PUBLICATION.json').exists()),ensure_ascii=False))
