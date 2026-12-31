"""Offline sanity check. Enter verified upper bounds only."""
from guard import *
def check(q):
    hardware(q['gpu'],q['driver'],q['cuda'],q['disk_gb']*10**9)
    duration=limits(dict(q,start_unix=0))
    setup,per,diag,transfer=[float(q[k]) for k in ['setup_and_calibration_seconds','branch_seconds','diagnostic_seconds','transfer_delete_seconds']]
    need(0<setup<=7200 and per>0 and diag>=1800 and transfer>=3000,'timing assumptions')
    worst=estimate(per,per,setup,diag,transfer)
    need(worst<duration and q['verified_quote'] is True,'headroom or quote')
    return dict(seconds=worst,remaining=duration-worst,upper_usd=q['fixed_usd']+duration*q['all_in_usd_per_hour']/3600)
if __name__=='__main__':
    import sys
    print(json.dumps(check(json.loads(Path(sys.argv[1]).read_bytes()))))
