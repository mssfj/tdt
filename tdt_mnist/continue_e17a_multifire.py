"""Continue the frozen worker pipeline with at most six independent workers."""
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/e17a-multifire-b128-20260911-r2'
PARENT=20565
EXISTING=20767
lock=threading.Lock()
active={}
completed=[]
events=[]


def dump(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


def status():
    dump(ROOT/'parallel_status.json',dict(complete=False,completed=len(completed),expected=12,active=active,events=events))


def task(pair):
    k,seed=pair
    name=f'b128-k{k}-seed{seed}'
    out=ROOT/'runs'/name
    with lock:
        active[name]=dict(k=k,seed=seed)
        status()
    if (k,seed)==(1,0):
        while not (out/'summary.json').exists():
            try:os.kill(EXISTING,0)
            except ProcessLookupError:raise RuntimeError('Existing worker exited without summary')
            time.sleep(2)
        # The original parent is stopped in subprocess.wait. Stop it permanently
        # only after its worker has completed, so it cannot launch duplicate runs.
        time.sleep(2)
        os.kill(PARENT,signal.SIGTERM)
        os.kill(PARENT,signal.SIGCONT)
        code=0
    else:
        assert not out.exists(),f'Existing output: {out}'
        command=[sys.executable,str(ROOT/'sources/run_e17a_multifire.py'),'worker','--root',str(ROOT),'--data',str(HERE/'data'),'--k',str(k),'--seed',str(seed)]
        dump(ROOT/'commands'/f'k{k}-seed{seed}.json',command)
        env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        with (ROOT/f'k{k}-seed{seed}.log').open('w') as f:
            p=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,env=env)
            with lock:
                active[name]['pid']=p.pid
                events.append(dict(name=name,pid=p.pid,started=time.time()))
                status()
            code=p.wait()
        if code:raise RuntimeError(f'{name} returncode={code}')
        assert (out/'summary.json').exists()
    with lock:
        completed.append(name)
        del active[name]
        events.append(dict(name=name,finished=time.time(),returncode=code))
        status()
        print(f'Completed {len(completed)}/12: {name}',flush=True)


def main():
    target=ROOT/'sources/continue_e17a_multifire.py'
    shutil.copy2(__file__,target)
    dump(ROOT/'execution_amendment.json',dict(reason='Low GPU utilization and CPU scheduling overhead; parallelize independent runs without changing training or evaluation',
         original_parent=PARENT,existing_worker=EXISTING,max_workers=6,cpu_threads_per_worker=1,
         cpu_quota_cores=7.68,science_conditions_unchanged=True,worker_sources_unchanged=True,
         test_results_consulted=False,script_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),time=time.time()))
    order=[(1,0),(8,0),(16,0),(32,0),(8,1),(16,1),(32,1),(1,1),(16,2),(32,2),(1,2),(8,2)]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(task,order))
        dump(ROOT/'status.json',dict(complete=False,training_complete=True,completed=12,expected=12))
        dump(ROOT/'parallel_status.json',dict(complete=True,completed=12,expected=12,events=events))
        subprocess.run([sys.executable,str(ROOT/'sources/run_e17a_multifire.py'),'report','--root',str(ROOT),'--data',str(HERE/'data')],check=True)
    except Exception as e:
        dump(ROOT/'parallel_error.json',dict(error=repr(e),time=time.time()))
        raise


if __name__=='__main__':main()
