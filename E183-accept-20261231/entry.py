import time,signal,sys,json,os
from pathlib import Path
start=time.monotonic()
assert __debug__
mode=sys.argv[1]
phases=['setup','bench','train','test','verify','audit','report']
book=Path('budget.json')
ledger=json.loads(book.read_bytes()) if book.exists() else {}
assert list(ledger)==phases[:phases.index(mode)]
left=600-sum(ledger.values())
assert left>2
ledger[mode]=left
book.write_text(json.dumps(ledger))
signal.setitimer(signal.ITIMER_REAL,left-1)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import steps as s
assert s.torch.get_num_threads()==1
import runpy,importlib.util
if mode in ['setup','test']:
    print('unqualified test resolution',importlib.util.find_spec('test'))
    runpy.run_path('./test.py',run_name='__main__')
if mode=='bench': s.bench(ledger,start)
if mode=='train': s.train()
if mode=='verify':
    runpy.run_path('./report.py')['verify']()
if mode=='audit': s.audit()
if mode=='report':
    runpy.run_path('./report.py')['main']()
ledger[mode]=time.monotonic()-start
book.write_text(json.dumps(ledger))
print(ledger,sum(ledger.values()))
