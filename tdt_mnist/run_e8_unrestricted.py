"""Run the preregistered E8 multifire follow-up using unmodified historical sources."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,os,json,hashlib,csv,time,itertools
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'tdt_mnist/results/e8-multifire-3000-20260909'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 import torch,torchvision
 manifest={'steps':3000,'blocks':[100000],'max_fires':[100000],'seeds':[0,1,2], 'workers':3,'python':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,'cpu_affinity':sorted(os.sched_getaffinity(0)), 'sources':{p.name:sha(p) for p in (R/'sources').glob('*.py')},'protocol_sha256':sha(R/'PROTOCOL_unrestricted.md'),'baseline_sha256':sha(ROOT/'tdt_mnist/results/length-grid-100k-20260905/per_seed.csv'),'data_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'tdt_mnist/data/MNIST/raw').glob('*') if p.is_file()}}
 (R/'manifest_unrestricted.json').write_text(json.dumps(manifest,indent=2)+'\n')
 env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
 def run(condition):
  b,k,s=condition; name=f'b{b}-k{k}-seed{s}'; out=R/'runs'/name
  if (out/'summary.json').exists():return name
  if out.exists():raise RuntimeError(f'Incomplete run exists: {out}')
  out.parent.mkdir(exist_ok=True)
  command=[sys.executable,str(R/'sources/train.py'),'--pool-shape','9','10','--hidden-size','1000','--expected-params','100000','--activation-precision','a32','--steps','3000','--block-size',str(b),'--max-fires',str(k),'--threshold','8','--measurements','64','--batch-size','128','--train-size','10000','--val-size','1000','--test-size','10000','--eval-every','500','--oracle-every','0','--data-seed','0','--batch-seed',str(s+100000),'--seed',str(s),'--device','cpu','--threads','1','--data-dir',str(ROOT/'tdt_mnist/data'),'--no-download','--output-dir',str(out)]
  (R/'commands').mkdir(exist_ok=True);(R/'commands'/f'{name}.json').write_text(json.dumps(command,indent=2)+'\n')
  with (R/f'{name}.log').open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
  print('COMPLETED',name,flush=True);return name
 conditions=list(itertools.product([100000],[100000],[0,1,2]))
 with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,conditions))
 (R/'training_complete_unrestricted.json').write_text(json.dumps({'complete':True,'runs':3,'time':time.time()})+'\n')
 print('ALL 3 UNRESTRICTED RUNS COMPLETE',flush=True)
if __name__=='__main__':main()
