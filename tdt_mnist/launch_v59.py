"""Serial GPU runner; configurations are frozen before each stage."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from experiment_v59 import ROOT, HERE, dump

def launch(configs):
    for cfg in configs:
        name=cfg['id'];path=ROOT/'configs'/f'{name}.json'
        if path.exists(): assert json.loads(path.read_text())==cfg, name
        else: dump(path,cfg)
    for cfg in configs:
        name=cfg['id'];out=ROOT/'runs'/name
        if (out/'summary.json').exists():continue
        if out.exists():raise RuntimeError('Incomplete run requires inspection: '+name)
        with (ROOT/f'{name}.log').open('w') as log:
            print('START',name,flush=True)
            process=subprocess.run([sys.executable,'-B',str(HERE/'experiment_v59.py'),'run','--config',str(ROOT/'configs'/f'{name}.json')],stdout=log,stderr=subprocess.STDOUT)
            if process.returncode:raise RuntimeError('Failed '+name+'; inspect log')
            print('DONE',name,flush=True)

def bp_config(name,seed=0,gain=1.,lr=.001,mode='dynamic',epochs=40):
    return dict(id=name,family='bp',seed=seed,gain=gain,lr=lr,scale_mode=mode,epochs=epochs,batch=128)

def tdt_config(name,**kw):
    cfg=dict(id=name,family='tdt',seed=0,gain=1.,K=64,b=128,batch=128,k=16,threshold=8,method='c8',steps=3000)
    cfg.update(kw);return cfg

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--manifest');args=ap.parse_args()
    if args.stage=='E23':
        configs=[]
        for gi,gain in enumerate([1.,.5,.25]):
            for mode in ['fixed','dynamic']:
                for lr in [.001,.003]:
                    configs.append(bp_config(f'E23-g{gi}-{mode}-lr{lr}-s0',gain=gain,mode=mode,lr=lr))
    else:configs=json.loads(Path(args.manifest).read_text())
    launch(configs)

if __name__=='__main__':main()
