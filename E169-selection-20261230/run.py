"""Linux entry point. Keep the budget supervisor independent of CUDA."""
import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from common import HERE, ROOT, PLAN, BLOCKED, BUDGET, read, save, key, sources

def supervise(root, command, limit, source, reserve=2.0):
    root.mkdir(exist_ok=True,parents=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = root/'budget.json'
        if not path.exists() and any(p.name!='lock' for p in root.iterdir()):
            raise RuntimeError('Refusing results without ledger')
        book = read(path) if path.exists() else dict(source=source,limit=limit,attempts=[])
        if book['source']!=source or book['limit']!=limit:
            raise RuntimeError('Inputs changed')
        remaining = limit-sum(r['charged'] for r in book['attempts'])
        if remaining<=reserve:
            print('No remaining budget',flush=True)
            return 124
        t = time.monotonic()
        entry = dict(start=time.time(),reserved=remaining,charged=remaining,state='reserved')
        book['attempts'].append(entry)
        save(path,book)
        deadline = t+remaining-reserve
        if time.monotonic()>=deadline:
            return 124
        env = dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(HERE.parent/'tdt_mnist'))
        # Inherit the lock. An orphan cannot overlap another attempt.
        proc = subprocess.Popen(command+[str(deadline),str(os.getpid())],env=env,
                                cwd=HERE,start_new_session=True,pass_fds=(lock.fileno(),))
        try:
            rc = proc.wait(timeout=max(0,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
            rc = 124
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        seconds = time.monotonic()-t
        entry.update(state='exited',returncode=rc,elapsed=seconds,charged=seconds,end=time.time())
        save(path,book)
        return rc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=['smoke','explore','confirm','report'])
    args = ap.parse_args()
    if args.mode=='confirm':
        print('UNDETERMINED:',BLOCKED)
        return 2
    if args.mode=='report':
        from report import report
        report(ROOT)
        return 0
    if args.mode=='smoke':
        os.environ['CUDA_VISIBLE_DEVICES']=''
        sys.path.insert(0,str(HERE.parent/'tdt_mnist'))
        from worker import smoke
        smoke()
        return 0
    if all((ROOT/key(item)/'done.json').is_file() for item in PLAN):
        from report import report
        report(ROOT)
        return 0
    rc = supervise(ROOT,[sys.executable,'-u','worker.py'],BUDGET['explore'],sources())
    from report import report
    report(ROOT)
    return rc

if __name__=='__main__':
    sys.exit(main())
