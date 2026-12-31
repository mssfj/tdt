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
        rate=float(cfg['all_in_usd_per_hour'])
        fixed=float(cfg['fixed_usd'])
        credit=float(cfg['available_usd'])
        if not (math.isfinite(rate) and rate>0 and math.isfinite(fixed) and fixed>=0 and math.isfinite(credit) and credit>=0):raise ValueError()
        funded=math.inf if cfg['auto_topup_verified'] is True else t+(credit-fixed)*3600/rate
        deadline=min(t+172800,funded)
        if deadline<=now:raise ValueError()
        origin=time.monotonic()+t-now
        mono=time.monotonic()+deadline-now
        reserve=max(3000,float(cfg['transfer_delete_seconds']))
        if call(i,key,'GET')!='running':raise RuntimeError()
        log('armed',instance=i,pid=os.getpid(),start=t,verified=True,stop_utc=deadline-2400,drain_utc=deadline-reserve)
        finish=None
        index=0
        pulse=progress=None
        pulse_seen=advanced=time.monotonic()
        last_wall=0
        last_utc=t
        while True:
            tick=time.monotonic()
            utc=max(time.time(),t+tick-origin)
            left=deadline-utc
            if left<=2400 or (out/'STOP_NOW').exists():break
            if not (out/'started').exists():
                pulse_seen=advanced=tick
            elif finish is None:
                live=out/'worker.live'
                if live.exists() and live.stat().st_mtime_ns!=pulse:
                    pulse=live.stat().st_mtime_ns
                    pulse_seen=tick
                marker=out/'progress.live'
                if marker.exists() and marker.stat().st_mtime_ns!=progress:
                    progress=marker.stat().st_mtime_ns
                    advanced=tick
                if tick-pulse_seen>600 or tick-advanced>900:
                    log('stall')
                    (out/'STOP').touch()
            if utc>=t+7200 and not (out/'forecast.json').exists():break
            while index<=24 and finish is None and (out/f'budget-{index:02}.json').exists():
                r=json.loads((out/f'budget-{index:02}.json').read_bytes())
                w=r['worst']
                if not (r['done']==index and last_utc<=r['utc']<=utc+2 and math.isfinite(w) and w>=last_wall and w>0):raise ValueError()
                if index==0:
                    cal=json.loads((out/'calibration.json').read_bytes())
                    if not (r['utc']<t+7200 and w==max(cal['wall'],cal['C']) and cal['steps']==84480):raise ValueError()
                elif len(list(out.glob('*/end.json')))<index:raise ValueError()
                work=(24-index)*1.1*w
                new=min(funded,r['utc']+work+cfg['diagnostic_seconds']+reserve+max(3600,.10*work))
                if not math.isfinite(new) or abs(new-r['deadline'])>.01:raise ValueError()
                deadline=new
                last_wall=w
                last_utc=r['utc']
                index+=1
                left=deadline-utc
                log('reforecast',done=index-1,stop_utc=deadline-2400,drain_utc=deadline-reserve)
            if left<=2400:break
            if left<=reserve or (out/'STOP').exists() or (out/'status.json').exists() or (out/'worker.done').exists():
                if finish is None:
                    finish=time.monotonic()+300
                    (out/'STOP').touch()
                    log('drain')
                if time.monotonic()>=finish:break
            log('heartbeat',remaining=int(left))
            time.sleep(min(20,left-2400,t+7200-utc if utc<t+7200 else 20))
    finally:stop(i,key)

if __name__=='__main__':
    try:watch(Path(sys.argv[1]),sys.argv[2])
    except BaseException:
        log('HOLD_external_stop_required')
        sys.exit(1)
