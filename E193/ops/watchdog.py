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
def watch(out,expected):
    i=os.environ.get('CONTAINER_ID','')
    key=os.environ.pop('CONTAINER_API_KEY','')
    cfg=json.loads((out/'rental.json').read_bytes())
    if not re.fullmatch('[1-9][0-9]*',i) or i!=expected or str(cfg['instance'])!=i or not key or not key.isprintable():raise ValueError()
    signal.signal(signal.SIGALRM,timeout)
    try:
        t=float(cfg['start_unix'])
        now=time.time()
        if not 0<t<=now<t+7200:raise ValueError()
        deadline=t+108000
        mono=time.monotonic()+deadline-now
        reserve=max(3000,float(cfg['transfer_delete_seconds']))
        if call(i,key,'GET')!='running':raise RuntimeError()
        log('armed',instance=i,pid=os.getpid(),start=t,verified=True,stop_utc=deadline-2400,drain_utc=deadline-reserve)
        finish=None
        while True:
            left=min(mono-time.monotonic(),deadline-time.time())
            if left<=2400 or (out/'STOP_NOW').exists():break
            if left<=108000-7200 and not (out/'forecast.json').exists():break
            if left<=reserve or (out/'STOP').exists() or (out/'status.json').exists() or (out/'worker.done').exists():
                if finish is None:
                    finish=time.monotonic()+300
                    (out/'STOP').touch()
                    log('drain')
                if time.monotonic()>=finish:break
            log('heartbeat',remaining=int(left))
            time.sleep(min(20,left-2400))
    finally:stop(i,key)

if __name__=='__main__':
    try:watch(Path(sys.argv[1]),sys.argv[2])
    except BaseException:
        log('HOLD_external_stop_required')
        sys.exit(1)
