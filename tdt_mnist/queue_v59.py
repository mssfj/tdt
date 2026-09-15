"""Continue already registered experiments after the active stage completes."""
import json
import time
from experiment_v59 import ROOT
from launch_v59 import launch
prerequisites=json.loads((ROOT/'E28-12k-manifest.json').read_text())
while not all((ROOT/'runs'/c['id']/'summary.json').exists() for c in prerequisites):
    time.sleep(10)
for manifest in ['E28-noise-manifest.json','E30-warm-manifest.json']:
    print('MANIFEST',manifest,flush=True)
    launch(json.loads((ROOT/manifest).read_text()))
print('QUEUE COMPLETE',flush=True)
