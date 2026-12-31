"""Offline. Replace the HTTPS transport before exercising any stop path."""
import io,contextlib,tempfile
from unittest.mock import patch
import watchdog as w
from pathlib import Path
import os,json
cfg=dict(instance="123",start_unix=100,all_in_usd_per_hour=1,fixed_usd=0)
assert w.cutoff(cfg,100)==16900
assert w.cutoff(dict(cfg,all_in_usd_per_hour=2,fixed_usd=2),100)==4300
for bad in [dict(cfg,start_unix=101),dict(cfg,all_in_usd_per_hour=0),dict(cfg,fixed_usd=10)]:
    try:w.cutoff(bad,100)
    except ValueError:pass
    else:raise AssertionError()
with tempfile.TemporaryDirectory() as d, patch.object(w.http.client,'HTTPSConnection') as client, patch.object(w.time,'sleep'),patch.object(w.time,'time',return_value=27701),patch.object(w.signal,'alarm'),patch.dict(os.environ,{'CONTAINER_ID':'123','CONTAINER_API_KEY':'mock-secret'}):
    out=Path(d)
    (out/'rental.json').write_text(json.dumps(cfg))
    log=io.StringIO()
    with contextlib.redirect_stdout(log):
        try:w.watch(out,'999')
        except ValueError:pass
        else:raise AssertionError()
        assert not client.called
        os.environ['CONTAINER_API_KEY']='mock-secret'
        c=client.return_value
        r=c.getresponse.return_value
        r.status=200
        r.read.side_effect=[TimeoutError(),b'{"success":false}',b'{"success":true}']
        w.watch(out,'123')
        assert (out/'STOP').exists() and c.request.call_count==3
        assert c.request.call_args.args[:3]==('PUT','/api/v0/instances/123/',b'{"state":"stopped"}')
        assert 'mock-secret' not in log.getvalue() and '"accepted"' in log.getvalue()
        os.environ['CONTAINER_API_KEY']='mock-secret'
        r.status=302
        try:w.watch(out,'123')
        except RuntimeError:pass
        else:raise AssertionError()
        assert c.request.call_count==9
print('PASS offline: time/cost, invalid input, ID mismatch, drain, stop only, timeout, false/true, no redirect, retries, redaction')

