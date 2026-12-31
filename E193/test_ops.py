from preflight import check

from guard import limits
q=dict(gpu='NVIDIA GeForce RTX 5060 Ti',driver='580.65.06',cuda='13.0',disk_gb=150,
    all_in_usd_per_hour=.14,fixed_usd=.3,available_usd=8,browser_interval_minutes=30,
    backup_ready=True,verified_quote=True,setup_and_calibration_seconds=7200,
    branch_seconds=3500,diagnostic_seconds=1800,transfer_delete_seconds=3000)
assert abs(check(q)['remaining']-3600)<1e-6
assert limits(dict(q,start_unix=10,all_in_usd_per_hour=.2,fixed_usd=1))==108010
for k,v in dict(gpu='RTX5090',driver='580.65.05',cuda='12.9',disk_gb=149,
    all_in_usd_per_hour=.30,available_usd=4.49,browser_interval_minutes=31,backup_ready=False,
    branch_seconds=3700,setup_and_calibration_seconds=7201,verified_quote=False).items():
    try:check(dict(q,**{k:v}))
    except RuntimeError:continue
    raise AssertionError(k)
assert check(dict(q,all_in_usd_per_hour=.21))['upper_usd']>5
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
