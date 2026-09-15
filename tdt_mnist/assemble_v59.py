"""Assemble the local report only after the full experiment driver completes."""
import subprocess
import sys
import time
from datetime import datetime,timezone
from experiment_v59 import ROOT,HERE,dump
while not (ROOT/'FINISHED.json').exists():time.sleep(10)
for program in ['endpoints_v59.py','build_v59.py']:
    subprocess.run([sys.executable,'-B',str(HERE/program)],check=True)
dump(ROOT/'PUBLICATION_READY.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),local_files_only=True))
print('LOCAL REPORT READY',flush=True)
