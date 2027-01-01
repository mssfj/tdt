"""Independent host stop only. Never print a key or API response."""
import http.client,json,math,os,re,signal,sys,time
from pathlib import Path

def request(i,key,method):
    c=http.client.HTTPSConnection('console.vast.ai',timeout=8)
    try:
        c.request(method,'/api/v0/instances/'+i+'/',b'{"state":"stopped"}' if method=='PUT' else None,
                  {'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        r=c.getresponse()
        if not 200<=r.status<300:return None
        body=json.loads(r.read(1048576))
        if method=='PUT':return body.get('success') is True
        row=body['instances']
        if isinstance(row,list):row,=row
        if str(row['id'])==i:return row['actual_status']
    finally:c.close()

def timeout(*_):raise TimeoutError()
def call(i,key,method):
    try:
        signal.alarm(12)
        return request(i,key,method)
    except Exception:return None
    finally:signal.alarm(0)
def log(event,**fields):
    try:print(json.dumps(dict(event=event,utc=int(time.time()),**fields)),flush=True)
    except OSError:pass
def stop(i,key):
    for n in range(1,7):
        log('stop_attempt',attempt=n,accepted=call(i,key,'PUT') is True)
        time.sleep(10)
        if call(i,key,'GET') in ('stopped','exited','offline_stopped'):
            log('confirmed_inactive')
            return
    raise RuntimeError('external stop needed')
import subprocess
def decision(left,age,done,drain,ack):
    if left<=300 or drain>=720 or (done and ack):return 'stop'
    if left<=900 or age>180:return 'interrupt'
    return 'drain' if done else 'run'
def kill(p):
    if p and p.poll() is None:
        p.terminate()
        try:p.wait(timeout=10)
        except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
def watch(root,i,start):
    key=os.environ.pop('CONTAINER_API_KEY','')
    if not re.fullmatch('[1-9][0-9]*',i) or i!=os.environ.get('CONTAINER_ID') or not key:raise ValueError('identity')
    signal.signal(signal.SIGALRM,timeout)
    if call(i,key,'GET')!='running':raise RuntimeError('verify instance externally')
    worker=None
    try:
        now=time.time();deadline=time.monotonic()+46800-(now-start)
        assert 0<start<=now<start+46800
        root.mkdir()
        (root/'live').write_text(json.dumps(dict(instance=i,start=start,watchdog=os.getpid())))
        for name in ['watch','pulse']:(root/name).touch()
        worker=subprocess.Popen([sys.executable,'run.py','gpu',str(root)],start_new_session=True,stdout=open(root/'worker.log','w'),stderr=subprocess.STDOUT)
        log('armed',worker=worker.pid,deadline=start+46800)
        drain=None
        while True:
            (root/'watch').touch()
            now=time.monotonic()
            left=min(deadline-now,start+46800-time.time())
            done=worker.poll() is not None
            if done and drain is None:drain=now;log('drain',rc=worker.returncode)
            action=decision(left,time.time()-(root/'pulse').stat().st_mtime,done,now-drain if drain else 0,(root/'OFFHOST_OK').exists())
            if action=='stop':break
            if not done and (action=='interrupt' or (root/'STOP').exists()):
                log('interrupt');kill(worker)
            time.sleep(3)
    finally:
        try:kill(worker)
        finally:stop(i,key)
if __name__=='__main__':watch(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
