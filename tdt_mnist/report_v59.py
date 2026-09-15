"""Rebuild tables/figures from saved results; never run learning or test."""
import csv
import hashlib
import json
import statistics
from datetime import datetime,timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_v59 import ROOT,HERE
from plateau_v59 import lineage,curve


def collect():
    rows=[]
    for path in sorted(ROOT.glob('runs/*/summary.json')):
        s=json.loads(path.read_text());c=s['config'];tpath=path.parent/'test.json'
        test=json.loads(tpath.read_text())['test'] if tpath.exists() else None
        total_seconds=total_examples=total_forwards=0
        nodes=lineage(path.parent.name) if c['family']=='tdt' else [path.parent.name]
        for name in nodes:
            z=json.loads((ROOT/'runs'/name/'summary.json').read_text())
            total_seconds+=z['seconds'];total_examples+=z.get('train_forward_examples',0)
            total_forwards+=z.get('candidate_forwards',z.get('updates',0))
        rows.append(dict(id=path.parent.name,experiment=path.parent.name.split('-')[0],family=c['family'],seed=c['seed'],method=c.get('method',c.get('scale_mode')),gain=c['gain'],K=c.get('K'),b=c.get('b'),batch=c['batch'],k=c.get('k'),threshold=c.get('threshold'),guard=c.get('guard',False),guard_batch=c.get('guard_batch'),tune_scales=c.get('tune_scales',False),full_state=c.get('full_state',False),full_batch=c.get('full_batch',False),resume_best=c.get('resume_best',False),min_gain=c.get('min_gain'),min_signal_scale=c.get('min_signal_scale',1e-5),per_layer_signal=c.get('per_layer_signal',False),resume=c.get('resume'),warmstart=c.get('warmstart'),best_step=s['best_step'],end_step=s.get('end_step',s['steps']),validation_accuracy=s['best_validation']['accuracy'],validation_loss=s['best_validation']['loss'],final_validation_accuracy=s['final_validation']['accuracy'],test_accuracy=test['accuracy'] if test else None,test_loss=test['loss'] if test else None,local_seconds=s['seconds'],lineage_seconds=total_seconds,lineage_train_forward_examples=total_examples,lineage_forward_batches=total_forwards))
    return rows


def main():
    rows=collect();ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'all_runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    screen=[r for r in rows if r['experiment'] in ['E25','E26','E27']]
    if screen:
        fig,ax=plt.subplots(figsize=(11,7))
        screen=sorted(screen,key=lambda r:r['validation_loss'],reverse=True)
        ax.plot([r['validation_accuracy']*100 for r in screen],range(len(screen)),'o')
        ax.set_yticks(range(len(screen)),[r['id'].replace('-s0','') for r in screen])
        ax.set_xlabel('Validation accuracy (%) at minimum validation loss');ax.set_xlim(75,100)
        ax.set_title('E25-E27: 3,000-interval screen (seed 0)');ax.grid(axis='x',alpha=.3)
        fig.tight_layout();fig.savefig(ROOT/'screening.png',dpi=160);plt.close(fig)
    extended=[r for r in rows if r['experiment']=='E28' and '12k' in r['id']]
    if extended:
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for r in extended:
            data=curve(r['id']);label=r['id'].replace('E28-','').replace('-12k-s0','')
            axes[0].plot([d['step'] for d in data],[d['accuracy']*100 for d in data],label=label)
            axes[1].plot([d['step'] for d in data],[d['loss'] for d in data],label=label)
        axes[0].set_ylabel('Validation accuracy (%)');axes[1].set_ylabel('Validation cross entropy')
        for ax in axes:ax.set_xlabel('TDT intervals');ax.grid(alpha=.3)
        axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(ROOT/'extensions.png',dpi=160);plt.close(fig)
    ledger=dict(generated_utc=datetime.now(timezone.utc).isoformat(),completed_runs=len(rows),test_evaluations=sum(r['test_accuracy'] is not None for r in rows),experiment_counts={e:sum(r['experiment']==e for r in rows) for e in sorted({r['experiment'] for r in rows})},training_loop_seconds=sum(r['local_seconds'] for r in rows))
    (ROOT/'ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    print(json.dumps(ledger,indent=2),flush=True)

if __name__=='__main__':main()
