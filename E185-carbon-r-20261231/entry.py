import time,signal,sys,json,os
from pathlib import Path
cpu=time.process_time();start=time.monotonic()
assert __debug__
mode=sys.argv[1]
phases=['setup','bench','train','verify','audit','report']
book=Path('budget.json')
ledger=json.loads(book.read_bytes()) if book.exists() else {}
assert list(ledger)==phases[:phases.index(mode)]
reserve=15 if Path('failed.log').exists() else 0
left=600-sum(ledger.values())-reserve
assert left>2
ledger[mode]=left
book.write_text(json.dumps(ledger))
signal.setitimer(signal.ITIMER_REAL,left-1)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import steps as s
assert s.torch.get_num_threads()==1
import runpy,importlib.util
if mode=='setup':
    path=Path('test.py').resolve()
    print('Explicit test path',path,s.sha(path))
    runpy.run_path(str(path),run_name='__main__')
if mode=='bench': s.bench(ledger,start-reserve)
if mode=='train': s.train()
if mode=='verify':
    runpy.run_path('./report.py')['verify']()
if mode=='audit': s.audit()
if mode=='report':
    runpy.run_path('./report.py')['main']()
ledger[mode]=time.monotonic()-start
book.write_text(json.dumps(ledger))
cost=Path('cpu.json')
usage=json.loads(cost.read_bytes()) if cost.exists() else {}
usage[mode]=time.process_time()-cpu
cost.write_text(json.dumps(usage))
print(ledger,sum(ledger.values()),'process',usage,sum(usage.values()))
assert sum(ledger.values())+reserve<=600 and sum(usage.values())+reserve<=600
print('Including setup reserve',sum(ledger.values())+reserve,sum(usage.values())+reserve)
