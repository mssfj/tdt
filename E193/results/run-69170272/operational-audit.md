# E193 operational audit for 69170272 2026-12-31T12:34:39.487088+00:00

The uploaded archive digest matched the requested SHA-256. Both manifests were checked in memory before extraction, covering 26 entries. The original archive and uploaded rental remain unmodified.
The measured driver and CUDA toolkit replace the quote values 580.65.06 and 13.2 in the dedicated copy.
Quote, funding, backup and browser attestations come from the uploaded rental. No external billing or backup verification performed.
Live API GET returned running. Codex 0.180.0 ChatGPT login confirmed. RTX 5060 Ti sm_120, driver 595.99.02, nvcc 13.0.88, Python 3.12.15, torch 2.10.0+cu130, CUDA tensor check, GPU build and both input hashes passed. Disk total 161061273600 bytes.
A standalone machine check before core initialization failed IEEE mode. The production import calls ref.setup() and machine passed unchanged. No learning started.
Startup took 3269 seconds. The original startup bound applies to arming. Calibration has its own 7200 seconds including verification wait. The read-only config is pinned by digest in the independent process. The initial D remains billing start plus 172800 seconds. Funding and all 24 branches include actual setup. Stall, drain, retry and scientific protocol remain in place. A forecast marker alone cannot release the timer.
The first rollback simulation expected exact wakeup despite injected 300 second jumps. The corrected test bounds that overshoot separately. Stop PUT is mocked only.

- start 1798717165 2026-12-31T11:39:25+00:00
- calibration_ready_unix 1798720434 2026-12-31T12:33:54+00:00
- calibration_deadline 1798727634 2026-12-31T14:33:54+00:00
- drain_utc 1798886965 2027-01-02T10:49:25+00:00
- stop_utc 1798887565 2027-01-02T10:59:25+00:00

## Live watchdog and preflight

```
{"event": "armed", "utc": 1798720434, "instance": "69170272", "pid": 11503, "start": 1798717165.0, "verified": true, "rental_sha256": "0da66042bd16633f26183492ac8981ea4b4f181c1e5765a38b674a60a61ce242", "calibration_ready_unix": 1798720434, "calibration_deadline": 1798727634, "stop_utc": 1798887565.0, "drain_utc": 1798886965.0} 2026-12-31T12:33:54+00:00
{"event": "heartbeat", "utc": 1798720434, "remaining": 169530} 2026-12-31T12:33:54+00:00
{"event": "heartbeat", "utc": 1798720454, "remaining": 169510} 2026-12-31T12:34:14+00:00
{"event": "heartbeat", "utc": 1798720474, "remaining": 169490} 2026-12-31T12:34:34+00:00
{"seconds": 136709.0, "credit_seconds_remaining": null, "estimated_usd": 13.892416666666666}
```

## SHA-256 before and after

```
f74b2963117522a7a99af36772432b28f38c2cd80856f86124156bf5d3652421 E193-restart.tar.gz
f5c0c4153736766df2b351e08865e12b6506babdb253b4ed7bdec3be73889e66 rental.json
0da66042bd16633f26183492ac8981ea4b4f181c1e5765a38b674a60a61ce242 e193-69170272/rental.json
b465b41488102bd8f5c8df1c8f6ce6a2cd9777006e03ecceb8508bb14fd4ec15 e193-audit/operational.patch
e193-audit/E193 95582ab13edbf71eeb93b68b0f577fe7884d2cdad28d322e48eb212d7d5009f3 SHA256SUMS
730f872a6f0f5bd8e84cd6159864b05fef0ab05326f02bd49072961143e82b18  OPS.md
ced977a6edb87bd43268c457df2a7a08d029f32cc5ab9a1cf7aab24351306406  build.sh
3688c6b2f5970fb38c5ce577042a42df48e24d4e0685c0c0a3f84a93736910ae  inputs.sh
af3ae6bf458208cd15dbd77a317c6c0a45f559da894a50f44d6f30c38402ff5f  E188.sha256
14a7151a20162eadc5bc608cc67a85ae26c3435cff2cae4a1931793778ea598f  engine.py
c5aa07ac63c01159e05ab9512e5dfe9655519f6154b9ce37d17cb2fd28e7f93f  guard.py
6392f3434e5223fb15a93ddf40a94ca7e980b5852fb847e79a25a57b4c3914d7  run.py
70c31138ec5b3f052cc1a1381d78f9a430bca05910b7022a88026d2c82c47506  preflight.py
92a8f8b7889c7fc7cead5dc520150a144ce6569a5242e861c8588215066b820a  verify.py
ffa4e5de3f08d2313ebd2736b2413ccf7c704149bd405338ab1113ad174b469d  pack.sh
beee6193857d1422794a95e3cbd3685106a2fe6462590eb5584a98d0bed24b51  test_ops.py
340bc254d45670b02808de09c64defacc8dcef5a7ae4ef89a98b001e497e285b  ops/watchdog.py
7f2e3495a43ef6969f9fe458467a5433db6ef78dd73764914cbb9504711f231a  ops/check_watchdog.py
780dfb89f913e6e778cacecc142cece9c6809d3abb5138607e29aabf141fd5d3  ops/quote.template.json
b7ae64331c33b9fb8889d527cf5fd3e497a72f8460c2f7cbc31fccb5c033dafd  ops/arm.sh
eca352c14503008b988418341c5ec282bbf3c249679b9ba23e4ea7c2598ad907  ops/start.sh
d004fd53b636479879da4d6c90697d22ca7ac196effcb73a0554412ab14b9b72  backup.py
ba27738a6f13aa93238c56866fb8f1fc1988b60b86e46efb8ac794d82593d8e9  ops/pull.sh

E193 eaf02db788f6675be702ea07bd052708849a0d3ca3e36050159bed1235f9d780 SHA256SUMS
98c0bf186b226757cb4906e965d0ba84c725d4c2b0ff7a577d78e9d2ed5b841d  OPS.md
ced977a6edb87bd43268c457df2a7a08d029f32cc5ab9a1cf7aab24351306406  build.sh
3688c6b2f5970fb38c5ce577042a42df48e24d4e0685c0c0a3f84a93736910ae  inputs.sh
af3ae6bf458208cd15dbd77a317c6c0a45f559da894a50f44d6f30c38402ff5f  E188.sha256
14a7151a20162eadc5bc608cc67a85ae26c3435cff2cae4a1931793778ea598f  engine.py
ca43b041821e87c51ad6a5e7a934d0aba5637c6accaa39ff22dd01e48c564e20  guard.py
6392f3434e5223fb15a93ddf40a94ca7e980b5852fb847e79a25a57b4c3914d7  run.py
7a601442c8958bf9103b352da39d16b9045c9236bfffac318e44a7448b0cb8ae  preflight.py
92a8f8b7889c7fc7cead5dc520150a144ce6569a5242e861c8588215066b820a  verify.py
ffa4e5de3f08d2313ebd2736b2413ccf7c704149bd405338ab1113ad174b469d  pack.sh
beee6193857d1422794a95e3cbd3685106a2fe6462590eb5584a98d0bed24b51  test_ops.py
5183a67729a66acef7f5fb38586d94c9bfe9e5101ad079a002e786033e54ee7a  ops/watchdog.py
5ee8169e980766b84da1444fd3ec2ac5d401fdc2f9b3025af2c57443e4082b30  ops/check_watchdog.py
780dfb89f913e6e778cacecc142cece9c6809d3abb5138607e29aabf141fd5d3  ops/quote.template.json
b7ae64331c33b9fb8889d527cf5fd3e497a72f8460c2f7cbc31fccb5c033dafd  ops/arm.sh
eca352c14503008b988418341c5ec282bbf3c249679b9ba23e4ea7c2598ad907  ops/start.sh
d004fd53b636479879da4d6c90697d22ca7ac196effcb73a0554412ab14b9b72  backup.py
ba27738a6f13aa93238c56866fb8f1fc1988b60b86e46efb8ac794d82593d8e9  ops/pull.sh

E188 unchanged 642fe3e52132bea55e8d25246a97d36928d952e2c5f5ba949c47106bdca39f86  core.py
dfbe72488a6aa3daeb76f86081739439ac5d4895e34698f0e43db7c55fb72801  network.py
a813563ff85ffc2cf712020bfe1acaa470bfb4764de9ed8bb3855c1b8e253da6  ordered.py
d2ec8fd6d3755ee2e711c3a6a319d7e6febb9eba6693cb00cfdd1027a6d80628  ordered.cu
79326b61c7000e97a71ae4e7a457b9f2448455301e0176f674fd644e7f08c6b5  quantizer.py
003d92fe8b8a8958467ab69c8ad65e66ac8a8daf004256c685644f9869283f4d  matched.py
716c5050ef93c32ab531b52a43744186378f51eaae19e7d7592b20e4b6450357  fixtures.py
8ef70ab2cbac3dde38ea9ea4c0affb93f0a75921dcf8360e50d3acde461d21ce  build.sh

```

## CPU tests using ops/check_watchdog.py and test_ops.py --ops-only plus readiness checks

```
Thu Dec 31 12:33:46 UTC 2026
OPS.md: OK
build.sh: OK
inputs.sh: OK
E188.sha256: OK
engine.py: OK
guard.py: OK
run.py: OK
preflight.py: OK
verify.py: OK
pack.sh: OK
test_ops.py: OK
ops/watchdog.py: OK
ops/check_watchdog.py: OK
ops/quote.template.json: OK
ops/arm.sh: OK
ops/start.sh: OK
backup.py: OK
ops/pull.sh: OK
core.py: OK
network.py: OK
ordered.py: OK
ordered.cu: OK
quantizer.py: OK
matched.py: OK
fixtures.py: OK
build.sh: OK
PASS offline independent timer, clock rollback, calibration timeout, completion, GET identity, PUT retry, outage, redaction
operational forecast {'done': 0, 'utc': 1798720427.1029544, 'worst': 6200, 'required': 168480.0, 'deadline': 1798905275.1029544, 'projected_usd': 10.314672672339281}
operational forecast {'done': 1, 'utc': 1798720427.1038818, 'worst': 6600, 'required': 171780.0, 'deadline': 1798908905.1038818, 'projected_usd': 10.50717272644043}
PASS detached session, live local heartbeat, Guard.release without external files, mocked stop verification
PASS price, coverage, hardware and time
PASS elapsed setup included and invalid readiness rejected
Thu Dec 31 12:33:47 UTC 2026
```

## Patch from E193 root

```diff
--- a/OPS.md
+++ b/OPS.md
@@ -97,3 +97,11 @@
 ```
 
 照合後すぐ削除し最終課金終了と総額を確認。未回収でも停止は延期しない。未回収・停止不能・残高逼迫は即報告し、無断の再起動、未保存削除、追加支出はしない。期限超過・未完はINCONCLUSIVE。
+
+## Exception for 69170272
+The original start_unix remains 1798717165 for billing, funding, initial D and forecasts.
+After setup and tests, create the dedicated rental.json once with integer calibration_ready_unix from UTC now.
+Ready and arming must precede start + 7200. The legacy 7200 setup_and_calibration_seconds quote
+field now budgets calibration alone on this rental. Preflight adds actual setup elapsed.
+The independent watchdog pins the config digest and expires unconfirmed calibration at ready + 7200
+or earlier drain. Waiting for parent verification consumes that window. Never reset it.
--- a/guard.py
+++ b/guard.py
@@ -1,5 +1,5 @@
 """Read-only cost controls. No credentials or contract operations."""
-import time,os,json,math,shutil,signal,subprocess
+import hashlib,time,os,json,math,shutil,signal,subprocess
 from pathlib import Path
 INITIAL=48*3600
 def need(ok,why):
@@ -40,7 +40,9 @@
 class Guard:
     def __init__(self,out):
         self.out=out
-        self.cfg=json.loads((out/'rental.json').read_bytes())
+        raw=(out/'rental.json').read_bytes()
+        self.config_sha=hashlib.sha256(raw).hexdigest()
+        self.cfg=json.loads(raw)
         from preflight import check
         check(self.cfg)
         self.diag=float(self.cfg['diagnostic_seconds'])
@@ -48,11 +50,13 @@
         self.start=float(self.cfg['start_unix'])
         self.instance=os.environ.get('CONTAINER_ID','')
         need(self.instance.isdigit() and self.instance==str(self.cfg['instance']),'instance mismatch')
-        need(self.start<=time.time(),'clock')
+        self.ready=self.cfg['calibration_ready_unix']
+        self.cal_end=self.ready+7200
+        need(0<self.start<=self.ready<=time.time()<self.cal_end and self.ready<self.start+7200,'clock')
         self.drain=self.end-max(3000.,float(self.cfg['transfer_delete_seconds']))
         self.phase='calibration'
         self.origin=time.monotonic()-(time.time()-self.start)
-        self.deadline=min(self.start+7200,self.drain)
+        self.deadline=self.deadline_initial=min(self.cal_end,self.drain)
         self.until=self.origin+(self.deadline-self.start)
         self.last=0
         self.pulse=0
@@ -65,9 +69,12 @@
         need(not (self.out/'STOP').exists() and not (self.out/'STOP_NOW').exists(),'stop requested')
         need(shutil.disk_usage(self.out).free>8*10**9,'free space')
         path=self.out/'watchdog.log'
-        need(now-path.stat().st_mtime<90,'watchdog stale')
+        need(-1<=now-path.stat().st_mtime<90,'watchdog stale')
         with path.open() as f:armed=json.loads(f.readline())
         need(armed['event']=='armed' and str(armed['instance'])==self.instance and abs(armed['stop_utc']-(self.end-2400))<1.01,'watchdog deadline')
+        need(armed['calibration_ready_unix']==self.ready and armed['calibration_deadline']==self.deadline_initial
+             and armed['drain_utc']==self.end-self.cfg['transfer_delete_seconds']
+             and armed['rental_sha256']==self.config_sha and self.ready<=armed['utc']<=now and armed['utc']<self.start+7200,'watchdog clocks')
         os.kill(int(armed['pid']),0)
         need(armed['verified'] is True and armed['start']==self.start,'host verification')
         need(os.getsid(armed['pid'])==armed['pid']!=os.getsid(0),'independent session')
@@ -77,6 +84,7 @@
     def schedule(self,done,worst):
         self.check()
         record=schedule(self.start,max(time.time(),self.start+time.monotonic()-self.origin),worst,done,self.cfg)
+        if done==0:need(record['utc']<self.deadline_initial,'late calibration')
         file=self.out/f'budget-{done:02}.json'
         tmp=file.with_suffix('.tmp')
         tmp.write_text(json.dumps(record,allow_nan=False))
--- a/preflight.py
+++ b/preflight.py
@@ -6,6 +6,11 @@
     duration=funded(q)
     setup,per,diag,transfer=[float(q[k]) for k in ['setup_and_calibration_seconds','branch_seconds','diagnostic_seconds','transfer_delete_seconds']]
     need(0<per<setup<=7200 and diag>=1800 and transfer>=3000,'timing assumptions')
+    if 'start_unix' in q or 'calibration_ready_unix' in q:
+        start,ready=q.get('start_unix'),q.get('calibration_ready_unix')
+        need(type(start) is int and type(ready) is int and 0<start<=ready<start+7200
+             and ready<=time.time() and setup==7200,'startup clock')
+        setup+=ready-start
     worst=estimate(per,per,setup,diag,transfer)
     need(math.isfinite(worst) and worst<duration and q['verified_quote'] is True,'headroom or quote')
     return dict(seconds=worst,credit_seconds_remaining=duration-worst if math.isfinite(duration) else None,
--- a/ops/watchdog.py
+++ b/ops/watchdog.py
@@ -1,5 +1,5 @@
 """Independent host stop only. Never print a key or API response."""
-import http.client,json,math,os,re,signal,sys,time
+import hashlib,http.client,json,math,os,re,signal,sys,time
 from pathlib import Path
 
 def request(i,key,method):
@@ -37,13 +37,16 @@
 def watch(out,expected):
     i=os.environ.get('CONTAINER_ID','')
     key=os.environ.pop('CONTAINER_API_KEY','')
-    cfg=json.loads((out/'rental.json').read_bytes())
+    raw=(out/'rental.json').read_bytes()
+    cfg=json.loads(raw)
     if not re.fullmatch('[1-9][0-9]*',i) or i!=expected or str(cfg['instance'])!=i or not key or not key.isprintable():raise ValueError()
     signal.signal(signal.SIGALRM,timeout)
     try:
         t=float(cfg['start_unix'])
         now=time.time()
-        if not 0<t<=now<t+7200:raise ValueError()
+        ready=cfg['calibration_ready_unix']
+        if not (type(cfg['start_unix']) is int and type(ready) is int and
+                0<t<=ready<=now<t+7200 and cfg['setup_and_calibration_seconds']==7200):raise ValueError()
         rate=float(cfg['all_in_usd_per_hour'])
         fixed=float(cfg['fixed_usd'])
         credit=float(cfg['available_usd'])
@@ -54,14 +57,16 @@
         origin=time.monotonic()+t-now
         mono=time.monotonic()+deadline-now
         reserve=max(3000,float(cfg['transfer_delete_seconds']))
+        cal_end=min(ready+7200,deadline-reserve)
+        if now>=cal_end:raise ValueError()
         if call(i,key,'GET')!='running':raise RuntimeError()
-        log('armed',instance=i,pid=os.getpid(),start=t,verified=True,stop_utc=deadline-2400,drain_utc=deadline-reserve)
+        log('armed',instance=i,pid=os.getpid(),start=t,verified=True,rental_sha256=hashlib.sha256(raw).hexdigest(),calibration_ready_unix=ready,calibration_deadline=cal_end,stop_utc=deadline-2400,drain_utc=deadline-reserve)
         finish=None
         index=0
         pulse=progress=None
         pulse_seen=advanced=time.monotonic()
         last_wall=0
-        last_utc=t
+        last_utc=ready
         while True:
             tick=time.monotonic()
             utc=max(time.time(),t+tick-origin)
@@ -81,14 +86,13 @@
                 if tick-pulse_seen>600 or tick-advanced>900:
                     log('stall')
                     (out/'STOP').touch()
-            if utc>=t+7200 and not (out/'forecast.json').exists():break
             while index<=24 and finish is None and (out/f'budget-{index:02}.json').exists():
                 r=json.loads((out/f'budget-{index:02}.json').read_bytes())
                 w=r['worst']
                 if not (r['done']==index and last_utc<=r['utc']<=utc+2 and math.isfinite(w) and w>=last_wall and w>0):raise ValueError()
                 if index==0:
                     cal=json.loads((out/'calibration.json').read_bytes())
-                    if not (r['utc']<t+7200 and w==max(cal['wall'],cal['C']) and cal['steps']==84480):raise ValueError()
+                    if not (r['utc']<cal_end and w==max(cal['wall'],cal['C']) and cal['steps']==84480):raise ValueError()
                 elif len(list(out.glob('*/end.json')))<index:raise ValueError()
                 work=(24-index)*1.1*w
                 new=min(funded,r['utc']+work+cfg['diagnostic_seconds']+reserve+max(3600,.10*work))
@@ -99,6 +103,7 @@
                 index+=1
                 left=deadline-utc
                 log('reforecast',done=index-1,stop_utc=deadline-2400,drain_utc=deadline-reserve)
+            if utc>=cal_end and (index==0 or not (out/'forecast.json').exists()):break
             if left<=2400:break
             if left<=reserve or (out/'STOP').exists() or (out/'status.json').exists() or (out/'worker.done').exists():
                 if finish is None:
@@ -107,7 +112,7 @@
                     log('drain')
                 if time.monotonic()>=finish:break
             log('heartbeat',remaining=int(left))
-            time.sleep(min(20,left-2400,t+7200-utc if utc<t+7200 else 20))
+            time.sleep(min(20,left-2400,cal_end-utc if utc<cal_end else 20))
     finally:stop(i,key)
 
 if __name__=='__main__':
--- a/ops/check_watchdog.py
+++ b/ops/check_watchdog.py
@@ -4,10 +4,11 @@
 from unittest.mock import patch
 import watchdog as w
 def case(mode):
-    now=[100.]
+    now=[3300.]
     calls=[]
     def sleep(n):
         now[0]+=n
+        if mode=='boundary' and now[0]==10500:(out/'pending').rename(out/'budget-00.json')
         if mode=='rollback':now[0]+=300
     def api(i,k,m):
         assert i=='123' and k=='sample'
@@ -16,24 +17,34 @@
         if mode=='outage':raise TimeoutError()
         if mode=='retry' and len(calls)<6:return None
         return True if m=='PUT' else 'exited'
-    with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,CONTAINER_ID='123',CONTAINER_API_KEY='sample'),patch.object(w,'request',api),patch.object(w.time,'time',lambda:100 if mode=='rollback' else now[0]),patch.object(w.time,'monotonic',lambda:now[0]),patch.object(w.time,'sleep',sleep),contextlib.redirect_stdout(io.StringIO()) as output:
+    with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,CONTAINER_ID='123',CONTAINER_API_KEY='sample'),patch.object(w,'request',api),patch.object(w.time,'time',lambda:3300 if mode=='rollback' else now[0]),patch.object(w.time,'monotonic',lambda:now[0]),patch.object(w.time,'sleep',sleep),contextlib.redirect_stdout(io.StringIO()) as output:
         out=Path(td)
-        (out/'rental.json').write_text(json.dumps(dict(instance=123,start_unix=100,all_in_usd_per_hour=.37,available_usd=14.7,fixed_usd=2.5,auto_topup_verified=True,transfer_delete_seconds=3000)))
+        (out/'rental.json').write_text(json.dumps(dict(instance=123,start_unix=100,setup_and_calibration_seconds=7200,
+            calibration_ready_unix={'future':3301,'before':99,'late':7300}.get(mode,3300),diagnostic_seconds=1800,all_in_usd_per_hour=.37,available_usd=14.7,fixed_usd=2.5,auto_topup_verified=True,transfer_delete_seconds=3000)))
         if mode!='cal':(out/'forecast.json').touch()
+        if mode in ('normal','rollback','boundary'):
+            stamp=10500 if mode=='boundary' else 3300
+            worst=(172900-stamp-4800)/29.04
+            (out/'calibration.json').write_text(json.dumps(dict(wall=worst,C=worst,steps=84480)))
+            (out/('pending' if mode=='boundary' else 'budget-00.json')).write_text(json.dumps(dict(done=0,utc=stamp,worst=worst,deadline=172900)))
         if mode=='stall':(out/'started').touch()
         if mode=='done':(out/'status.json').touch()
         if mode=='retry':(out/'STOP_NOW').touch()
         try:w.watch(out,'321' if mode=='id' else '123')
-        except (ValueError,RuntimeError):assert mode in ('id','outage','bad_auth')
-        else:assert mode not in ('id','outage','bad_auth')
+        except (ValueError,RuntimeError):assert mode in ('id','outage','bad_auth','future','before','late','boundary')
+        else:assert mode not in ('id','outage','bad_auth','future','before','late','boundary')
         assert 'sample' not in output.getvalue()
-        puts=[t-100 for m,t in calls if m=='PUT']
+        puts=[t-3300 for m,t in calls if m=='PUT']
         if mode=='id':assert not calls
         else:
             assert len(puts)==dict(outage=6,retry=3).get(mode,1)
             assert puts[0]<=dict(stall=920,done=300,retry=0,cal=7200,bad_auth=0).get(mode,170400)
-            if mode=='normal':assert puts[0]==170100
-for m in ('stall','normal','id','outage','rollback','done','cal','retry','bad_auth'):case(m)
+            if mode=='normal':assert puts[0]==166900
+            if mode=='rollback':assert 166900<=puts[0]<167540
+            if mode in ('cal','marker'):assert puts[0]==7200
+            if mode in ('future','before','late'):assert puts[0]==0
+            if mode=='boundary':assert puts[0]==7200 and 'reforecast' not in output.getvalue()
+for m in ('future','before','late','marker','boundary','stall','normal','id','outage','rollback','done','cal','retry','bad_auth'):case(m)
 with patch.object(w.http.client,'HTTPSConnection') as ctor:
     conn=ctor.return_value
     r=conn.getresponse.return_value
@@ -54,7 +65,7 @@
         all_in_usd_per_hour=.21,fixed_usd=.3,available_usd=18,auto_topup_verified=True,browser_interval_minutes=30,
         backup_ready=True,verified_quote=True,setup_and_calibration_seconds=7200,
         branch_seconds=3500,diagnostic_seconds=1800,transfer_delete_seconds=3000,
-        instance='123',start_unix=time.time()-1)
+        instance='123',start_unix=int(time.time())-3200,calibration_ready_unix=int(time.time()))
     (out/'rental.json').write_text(json.dumps(q))
     code="""import watchdog as w,sys
 w.request=lambda i,k,m: True if m=='PUT' else ('exited' if (w.Path(sys.argv[1])/'STOP_NOW').exists() else 'running')
@@ -71,6 +82,17 @@
             with patch('guard.shutil.disk_usage') as storage:
                 storage.return_value.free=150000000000
                 g=Guard(out)
+                assert g.deadline==q['calibration_ready_unix']+7200
+                g.check(5100)
+                rental=out/'rental.json'
+                rental.write_text(json.dumps(dict(q,calibration_ready_unix=q['calibration_ready_unix']-1)))
+                try:Guard(out)
+                except RuntimeError as e:assert 'watchdog clocks' in str(e)
+                else:raise AssertionError('changed anchor')
+                rental.write_text(json.dumps(q))
+                try:g.check(7200)
+                except RuntimeError:pass
+                else:raise AssertionError('deadline')
                 (out/'calibration.json').write_text(json.dumps(dict(wall=6200,C=6100,steps=84480)))
                 g.release(6100,6200)
                 assert g.deadline>g.start+48*3600
--- a/SHA256SUMS
+++ b/SHA256SUMS
@@ -1,16 +1,16 @@
-730f872a6f0f5bd8e84cd6159864b05fef0ab05326f02bd49072961143e82b18  OPS.md
+98c0bf186b226757cb4906e965d0ba84c725d4c2b0ff7a577d78e9d2ed5b841d  OPS.md
 ced977a6edb87bd43268c457df2a7a08d029f32cc5ab9a1cf7aab24351306406  build.sh
 3688c6b2f5970fb38c5ce577042a42df48e24d4e0685c0c0a3f84a93736910ae  inputs.sh
 af3ae6bf458208cd15dbd77a317c6c0a45f559da894a50f44d6f30c38402ff5f  E188.sha256
 14a7151a20162eadc5bc608cc67a85ae26c3435cff2cae4a1931793778ea598f  engine.py
-c5aa07ac63c01159e05ab9512e5dfe9655519f6154b9ce37d17cb2fd28e7f93f  guard.py
+ca43b041821e87c51ad6a5e7a934d0aba5637c6accaa39ff22dd01e48c564e20  guard.py
 6392f3434e5223fb15a93ddf40a94ca7e980b5852fb847e79a25a57b4c3914d7  run.py
-70c31138ec5b3f052cc1a1381d78f9a430bca05910b7022a88026d2c82c47506  preflight.py
+7a601442c8958bf9103b352da39d16b9045c9236bfffac318e44a7448b0cb8ae  preflight.py
 92a8f8b7889c7fc7cead5dc520150a144ce6569a5242e861c8588215066b820a  verify.py
 ffa4e5de3f08d2313ebd2736b2413ccf7c704149bd405338ab1113ad174b469d  pack.sh
 beee6193857d1422794a95e3cbd3685106a2fe6462590eb5584a98d0bed24b51  test_ops.py
-340bc254d45670b02808de09c64defacc8dcef5a7ae4ef89a98b001e497e285b  ops/watchdog.py
-7f2e3495a43ef6969f9fe458467a5433db6ef78dd73764914cbb9504711f231a  ops/check_watchdog.py
+5183a67729a66acef7f5fb38586d94c9bfe9e5101ad079a002e786033e54ee7a  ops/watchdog.py
+5ee8169e980766b84da1444fd3ec2ac5d401fdc2f9b3025af2c57443e4082b30  ops/check_watchdog.py
 780dfb89f913e6e778cacecc142cece9c6809d3abb5138607e29aabf141fd5d3  ops/quote.template.json
 b7ae64331c33b9fb8889d527cf5fd3e497a72f8460c2f7cbc31fccb5c033dafd  ops/arm.sh
 eca352c14503008b988418341c5ec282bbf3c249679b9ba23e4ea7c2598ad907  ops/start.sh
```
