"""Offline only. No network, advancing test clock."""
import contextlib,io,json,os,tempfile
from pathlib import Path
from unittest.mock import patch
import watchdog as w
def case(mode):
    now=[100.]
    calls=[]
    def sleep(n):
        now[0]+=n
        if mode=='rollback':now[0]+=300
    def api(i,k,m):
        assert i=='123' and k=='sample'
        calls.append((m,now[0]))
        if len(calls)==1:return None if mode=='bad_auth' else 'running'
        if mode=='outage':raise TimeoutError()
        if mode=='retry' and len(calls)<6:return None
        return True if m=='PUT' else 'exited'
    with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,CONTAINER_ID='123',CONTAINER_API_KEY='sample'),patch.object(w,'request',api),patch.object(w.time,'time',lambda:100 if mode=='rollback' else now[0]),patch.object(w.time,'monotonic',lambda:now[0]),patch.object(w.time,'sleep',sleep),contextlib.redirect_stdout(io.StringIO()) as output:
        out=Path(td)
        (out/'rental.json').write_text(json.dumps(dict(instance=123,start_unix=100,all_in_usd_per_hour=.37,available_usd=14.7,fixed_usd=2.5,auto_topup_verified=True,transfer_delete_seconds=3000)))
        if mode!='cal':(out/'forecast.json').touch()
        if mode=='stall':(out/'started').touch()
        if mode=='done':(out/'status.json').touch()
        if mode=='retry':(out/'STOP_NOW').touch()
        try:w.watch(out,'321' if mode=='id' else '123')
        except (ValueError,RuntimeError):assert mode in ('id','outage','bad_auth')
        else:assert mode not in ('id','outage','bad_auth')
        assert 'sample' not in output.getvalue()
        puts=[t-100 for m,t in calls if m=='PUT']
        if mode=='id':assert not calls
        else:
            assert len(puts)==dict(outage=6,retry=3).get(mode,1)
            assert puts[0]<=dict(stall=920,done=300,retry=0,cal=7200,bad_auth=0).get(mode,170400)
            if mode=='normal':assert puts[0]==170100
for m in ('stall','normal','id','outage','rollback','done','cal','retry','bad_auth'):case(m)
with patch.object(w.http.client,'HTTPSConnection') as ctor:
    conn=ctor.return_value
    r=conn.getresponse.return_value
    r.status=200
    r.read.return_value=b'{"instances":{"id":123,"actual_status":"running"}}'
    assert w.request('123','sample','GET')=='running' and w.request('124','sample','GET') is None
    r.status=302
    assert w.request('123','sample','PUT') is None
    assert conn.request.call_args.args[:3]==('PUT','/api/v0/instances/123/',b'{"state":"stopped"}')
print('PASS offline independent timer, clock rollback, calibration timeout, completion, GET identity, PUT retry, outage, redaction')
# Exercise a live detached session, using an in-process stub transport.
import subprocess,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from guard import Guard
with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,CONTAINER_ID='123',CONTAINER_API_KEY='sample'):
    out=Path(td)
    q=dict(gpu='NVIDIA GeForce RTX 5060',driver='580.65.06',cuda='13.0',disk_gb=150,
        all_in_usd_per_hour=.21,fixed_usd=.3,available_usd=18,auto_topup_verified=True,browser_interval_minutes=30,
        backup_ready=True,verified_quote=True,setup_and_calibration_seconds=7200,
        branch_seconds=3500,diagnostic_seconds=1800,transfer_delete_seconds=3000,
        instance='123',start_unix=time.time()-1)
    (out/'rental.json').write_text(json.dumps(q))
    code="""import watchdog as w,sys
w.request=lambda i,k,m: True if m=='PUT' else ('exited' if (w.Path(sys.argv[1])/'STOP_NOW').exists() else 'running')
sleep=w.time.sleep
w.time.sleep=lambda n:sleep(.05)
w.watch(w.Path(sys.argv[1]),'123')"""
    log=out/'watchdog.log'
    with log.open('w') as fp:
        proc=subprocess.Popen([sys.executable,'-u','-c',code,td],cwd=Path(__file__).resolve().parent,start_new_session=True,stdout=fp)
        try:
            for _ in range(100):
                if 'heartbeat' in log.read_text():break
                time.sleep(.05)
            with patch('guard.shutil.disk_usage') as storage:
                storage.return_value.free=150000000000
                g=Guard(out)
                (out/'calibration.json').write_text(json.dumps(dict(wall=6200,C=6100,steps=84480)))
                g.release(6100,6200)
                assert g.deadline>g.start+48*3600
                (out/'forecast.json').touch()
                (out/'193001-R0').mkdir()
                (out/'193001-R0/end.json').touch()
                g.schedule(1,6600)
                for _ in range(100):
                    if log.read_text().count('reforecast')==2:break
                    time.sleep(.05)
                assert log.read_text().count('reforecast')==2
            (out/'STOP_NOW').touch()
            assert proc.wait(timeout=4)==0 and 'confirmed_inactive' in log.read_text()
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
print('PASS detached session, live local heartbeat, Guard.release without external files, mocked stop verification')
