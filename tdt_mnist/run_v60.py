"""Serial E34 queue; fail closed and assemble saved-data report on completion."""
import json,subprocess,sys,hashlib
from datetime import datetime,timezone
from pathlib import Path
from experiment_v60 import ROOT,HERE
from experiment_v59 import dump

def main():
    gate=json.loads((ROOT/'E34-gate.json').read_text())
    assert gate['complete'] and gate['selected']=='E31-output-r0.05-k8'
    jobs=[dict(id=f'E34-{method}-s{seed}',method=method,seed=seed,seconds=600) for seed in range(3) for method in ['ste','output','c8']]
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),jobs=jobs,test_evaluations=0)
    p=ROOT/'E34-manifest.json'
    if p.exists():assert json.loads(p.read_text())['jobs']==jobs
    else:dump(p,manifest)
    sd=ROOT/'E34-sources';sd.mkdir(exist_ok=True)
    for name in ['train_v60.py','run_v60.py','summarize_v60.py','report_v60.py','experiment_v60.py','experiment_v59.py','E31_E34_V60_PROTOCOL.md']:
        src=HERE/name;dst=sd/name
        if dst.exists():assert dst.read_bytes()==src.read_bytes(),name
        else:dst.write_bytes(src.read_bytes())
    dump(ROOT/'E34-source-hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sd.iterdir()})
    for job in jobs:
        if (ROOT/'runs'/job['id']/'summary.json').exists():continue
        dump(ROOT/'active.json',dict(**job,started_utc=datetime.now(timezone.utc).isoformat()))
        print('START',job['id'],flush=True)
        with (ROOT/f"{job['id']}.log").open('w') as log:
            result=subprocess.run([sys.executable,'-B',str(HERE/'train_v60.py'),'--method',job['method'],'--seed',str(job['seed']),'--seconds',str(job['seconds'])],stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            dump(ROOT/'FAILED.json',dict(job=job,returncode=result.returncode));raise RuntimeError(job['id'])
        print('DONE',job['id'],flush=True)
    dump(ROOT/'E34-FINISHED.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),jobs=jobs,test_evaluations=0))
    subprocess.run([sys.executable,'-B',str(HERE/'report_v60.py')],check=True)
    dump(ROOT/'active.json',dict(status='complete'))
    print('V6.0 FIRST STAGE COMPLETE',flush=True)
if __name__=='__main__':main()
