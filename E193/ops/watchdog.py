"""Host setup only. No account key, shell, redirects, destroy or start."""
import http.client, json, math, os, re, signal, sys, time
from pathlib import Path

def cutoff(cfg, now):
    start,rate,fixed=(float(cfg[k]) for k in ('start_unix','all_in_usd_per_hour','fixed_usd'))
    if not (0 < start <= now and 0 < rate < math.inf and 0 <= fixed < 5):
        raise ValueError()
    return start + min(108000.,3600*(5-fixed)/rate)-1200

def stop(instance,key):
    c=http.client.HTTPSConnection('console.vast.ai',timeout=8)
    try:
        c.request('PUT','/api/v0/instances/'+instance+'/',b'{"state":"stopped"}',
                  {'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        r=c.getresponse()
        return r.status,200<=r.status<300 and json.loads(r.read(4096)).get('success') is True
    finally:
        c.close()

def timeout(*_): raise TimeoutError()
def log(event,**fields):
    try:print(json.dumps(dict(utc=int(time.time()),event=event,**fields)),flush=True)
    except OSError:pass

def watch(out,expected):
    iid=os.environ.get('CONTAINER_ID','')
    key=os.environ.pop('CONTAINER_API_KEY','')
    if not re.fullmatch('[1-9][0-9]*',iid) or iid!=expected or not key or not key.isprintable():
        raise ValueError()
    signal.signal(signal.SIGALRM,timeout)
    end=cutoff(json.loads((out/'rental.json').read_bytes()),time.time())
    if str(json.loads((out/'rental.json').read_bytes())['instance'])!=iid: raise ValueError()
    limit=time.monotonic()+end-time.time()
    log('armed',instance=iid,pid=os.getpid(),stop_utc=int(end),drain_utc=int(end-1200))
    drain=False
    while True:
        left=min(limit-time.monotonic(),end-time.time())
        if left<=1200 and not drain:
            try:
                (out/'STOP').touch()
                drain=True
                log('drain')
            except OSError: log('drain_failed')
        if left<=0:break
        log('heartbeat',remaining=int(left))
        time.sleep(min(left,30))
    for attempt in range(1,7):
        log('request',attempt=attempt)
        try:
            signal.alarm(12)
            status,ok=stop(iid,key)
        except Exception:
            status,ok=0,False
        finally:
            signal.alarm(0)
        log('accepted' if ok else 'unconfirmed',status=status)
        if ok:return
        if attempt<6:time.sleep(10)
    raise RuntimeError()

if __name__=='__main__':
    try:
        watch(Path(sys.argv[1]),sys.argv[2])
    except Exception:
        log('HOLD_external_stop_required')
        sys.exit(1)

