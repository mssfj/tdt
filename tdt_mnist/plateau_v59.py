"""Adaptive E28 extensions with explicit validation-only plateau checks."""
import argparse
import csv
import json
from experiment_v59 import ROOT,dump
from launch_v59 import launch

def summary(name):return json.loads((ROOT/'runs'/name/'summary.json').read_text())
def lineage(name):
    cfg=json.loads((ROOT/'runs'/name/'config.json').read_text())
    return (lineage(cfg['resume']) if cfg.get('resume') else [])+[name]

def curve(name):
    rows=[]
    for node in lineage(name):
        with (ROOT/'runs'/node/'metrics.csv').open() as f:
            rows.extend(dict(step=int(r['step']),loss=float(r['val_loss']),accuracy=float(r['val_accuracy']),train_loss=float(r['train_probe_loss'])) for r in csv.DictReader(f))
    return rows

def plateau(name):
    rows=curve(name);end=rows[-1]['step'];checks=[]
    for stop in [end-6000,end]:
        before=[r for r in rows if r['step']<=stop-6000]
        after=[r for r in rows if r['step']<=stop]
        if not before:return dict(passed=False,end=end,checks=checks)
        b=min(before,key=lambda r:r['loss']);a=min(after,key=lambda r:r['loss'])
        rel=(b['loss']-a['loss'])/b['loss']
        # Accuracy is assessed independently as the best seen in each prefix.
        accuracy_gain=max(r['accuracy'] for r in after)-max(r['accuracy'] for r in before)
        checks.append(dict(stop=stop,relative_loss_improvement=rel,accuracy_improvement=accuracy_gain,passed=rel<.002 and accuracy_gain<.001))
    return dict(passed=all(c['passed'] for c in checks),end=end,checks=checks)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['status','extend']);p.add_argument('--ids',nargs='+',required=True);p.add_argument('--target',type=int);a=p.parse_args()
    records={name:plateau(name) for name in a.ids}
    dump(ROOT/'plateau'/f'E28-status-{max(r["end"] for r in records.values())}.json',records)
    print(json.dumps(records,indent=2),flush=True)
    if a.action=='extend':
        configs=[]
        for name in a.ids:
            s=summary(name);c=s['config'].copy();end=s['end_step']
            label=name.split('-12k')[0].split('-24k')[0].split('-48k')[0].split('-96k')[0].split('-192k')[0]
            c.update(id=f'{label}-{a.target//1000}k-s0',resume=name,steps=a.target-end)
            assert c['steps']>0;configs.append(c)
        dump(ROOT/f'E28-{a.target//1000}k-manifest.json',configs);launch(configs)
