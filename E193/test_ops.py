from preflight import check

from guard import limits,schedule,blind
q=dict(gpu='NVIDIA GeForce RTX 5060 Ti',driver='580.65.06',cuda='13.0',disk_gb=150,
    all_in_usd_per_hour=.14,fixed_usd=.3,available_usd=8,auto_topup_verified=False,browser_interval_minutes=30,
    backup_ready=True,verified_quote=True,setup_and_calibration_seconds=7200,
    branch_seconds=3500,diagnostic_seconds=1800,transfer_delete_seconds=3000)
assert abs(check(q)['estimated_usd']-4.36)<1e-6
auto=dict(q,auto_topup_verified=True,available_usd=14.70,all_in_usd_per_hour=.37,fixed_usd=2.50,branch_seconds=4600)
assert check(auto)['seconds']>36*3600
assert limits(dict(auto,start_unix=10))==172810
assert blind(1300,780,1800,3000)['advisory_only']
for t in range(25):
    r=schedule(0,6000+4600*t,4600,t,auto)
    assert r['required']==(24-t)*1.10*4600+4800
    assert r['deadline']>r['utc']+r['required']
try:schedule(0,6100,4700,0,dict(auto,auto_topup_verified=False))
except RuntimeError:pass
else:raise AssertionError('credit')
for k,v in dict(gpu='RTX5090',driver='580.65.05',cuda='12.9',disk_gb=149,
    all_in_usd_per_hour=.30,available_usd=4.35,browser_interval_minutes=31,backup_ready=False,
    branch_seconds=7400,setup_and_calibration_seconds=7201,verified_quote=False).items():
    try:check(dict(q,**{k:v}))
    except RuntimeError:continue
    raise AssertionError(k)
assert check(dict(q,all_in_usd_per_hour=.21))['estimated_usd']>5
print('PASS price, coverage, hardware and time')
if __name__=='__main__' and '--ops-only' in __import__('sys').argv:raise SystemExit
from run import decide
pairs={p:[[0.,0.]]*6 for p in ['RA-R0','RB-R0','S-R0','RB-RA','S-RA','S-RB']}
def pick():return decide(pairs)['selection']
assert pick()=='NO GO'
pairs['S-R0']=[[.6,-.1]]*5+[[0.,0.]]
assert pick()=='S'
pairs['RA-R0']=[[.5,-.1]]*6
pairs['RB-R0']=[[.6,-.1]]*6
assert pick()=='RA'
pairs['RB-RA']=[[.25,0.]]*6
assert pick()=='RB'
pairs['S-RB']=[[.25,.01]]*6
assert pick()=='RB'
pairs['S-RB']=[[.25,0.]]*6
assert pick()=='S'
for k in ['S-R0','RA-R0','RB-R0']:pairs[k]=[[.75,-.1]]*4+[[0.,-.1]]*2
assert pick()=='NO GO'
print('PASS synthetic quote, time, driver, budget and paired decisions')
