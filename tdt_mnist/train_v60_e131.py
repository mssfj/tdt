"""Frozen 24-run, 30-second paired recheck of four existing promising families."""
import ast,json,time,shutil
from pathlib import Path
import torch
import e131_family80,e131_family62,e131_family66,e131_family104
from experiment_v59 import HERE,setup,datasets,dump
from experiment_v60_e40 import sha
R=HERE/'results/e131-v60-20260924'
@torch.no_grad()
def main():
 R.mkdir(exist_ok=False);src=R/'sources';src.mkdir();todo=['train_v60_e131'];seen=set()
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);p=HERE/(n+'.py');s=p.read_text();shutil.copy2(p,src/p.name)
  for node in ast.walk(ast.parse(s)):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if name and (HERE/(name.split('.')[0]+'.py')).exists():todo.append(name.split('.')[0])
 for name in ['E131_RESCREEN_PROTOCOL.md','SEARCH_BUDGET_AMENDMENT.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md']:shutil.copy2(HERE/name,src/name)
 parents={};inp=R/'inputs';inp.mkdir()
 for num,folder,mode in [(62,'e61-v60-20260920','control'),(66,'e65-v60-20260920','rms_reset')]:
  for seed in range(3):
   p=HERE/f'results/{folder}/screen/{mode}-s{seed}/last.pt';dest=inp/f'e{num}-parent-s{seed}.pt';shutil.copy2(p,dest);parents[f'e{num}-s{seed}']=dict(path=str(p),sha256=sha(p),copy=str(dest))
 dump(R/'parents.json',parents);dump(R/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})
 dump(R/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
 setup(0);t=time.perf_counter();data=datasets();dump(R/'data.json',dict(seconds=time.perf_counter()-t))
 for n,module,modes in [(80,e131_family80,['rms','innovation']),(62,e131_family62,['control','ema05']),(66,e131_family66,['b512_carry','b2048_carry']),(104,e131_family104,['rms','pooled'])]:
  for pair in range(3):
   seed=pair+3 if n in [80,104] else pair
   for mode in modes if pair%2==0 else modes[::-1]:
    print('START E131',n,mode,'seed',seed,'pair',pair,flush=True);module.train(mode,data,seed,pair)
  dump(R/f'FINISHED-e{n}.json',dict(status='complete',runs=6))
 dump(R/'TRAINING_FINISHED.json',dict(status='complete',runs=24,test_evaluations=0))
if __name__=='__main__':main()
