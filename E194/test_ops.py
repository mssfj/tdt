from unittest.mock import patch
import watchdog as w
import sys,subprocess
def tests(root):
    assert w.decision(901,180,False,0,False)=='run'
    assert w.decision(901,181,False,0,False)=='interrupt'
    assert w.decision(900,0,False,0,False)=='interrupt'
    assert w.decision(300,0,False,0,False)=='stop'
    assert w.decision(901,0,True,719,False)=='drain'
    assert w.decision(901,0,True,720,False)=='stop'
    assert w.decision(901,0,True,0,True)=='stop'
    p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
    w.kill(p);assert p.poll() is not None
    with patch.object(w,'call',side_effect=[True,'stopped']) as api,patch.object(w.time,'sleep'):
        w.stop('1','dummy')
        assert [e.args[2] for e in api.call_args_list]==['PUT','GET']
    p=subprocess.run([sys.executable,'run.py','gpu',str(root)],capture_output=True)
    assert p.returncode and (root/'terminal.tar.gz.sha256').exists() and 'BLOCKED' in (root/'terminal/status.json').read_text()
