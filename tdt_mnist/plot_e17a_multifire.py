"""Render saved E17a multifire results without evaluating any model."""
import argparse
import csv
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(root):
    summary=read(root/'aggregate.csv')
    seeds=read(root/'per_seed.csv')
    curves=read(root/'learning_curves.csv')
    fires=read(root/'interval_fires.csv')
    colors=['#556575','#14866d','#3276bb','#b36724']
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    ks=[int(r['k']) for r in summary]
    pos=np.arange(4)
    for i,(k,c,r) in enumerate(zip(ks,colors,summary)):
        ax[0,0].errorbar(i,float(r['test_percent_mean']),yerr=float(r['test_percent_sd']),fmt='o',color=c,capsize=5)
        vals=[float(t['test_percent']) for t in seeds if int(t['k'])==k]
        ax[0,0].scatter(np.linspace(i-.12,i+.12,3),vals,s=18,color=c,alpha=.6)
        steps=sorted({int(t['step']) for t in curves})
        for metric,axis in [('validation_percent',ax[0,1]),('validation_loss',ax[1,0])]:
            values=[[float(t[metric]) for t in curves if int(t['k'])==k and int(t['step'])==step] for step in steps]
            means=np.array([statistics.mean(v) for v in values]);sd=np.array([statistics.stdev(v) for v in values])
            axis.plot(steps,means,color=c,label=f'k={k}')
            axis.fill_between(steps,means-sd,means+sd,color=c,alpha=.1)
        windows=list(range(500,12001,500))
        means=[statistics.mean(int(t['fires']) for t in fires if int(t['k'])==k and end-500<int(t['step'])<=end) for end in windows]
        ax[1,1].plot(windows,means,color=c,label=f'k={k}')
    ax[0,0].set(xticks=pos,xticklabels=[str(k) for k in ks],xlabel='Maximum simultaneous updates k',ylabel='Final test accuracy (%)',title='Final test: mean ± sample SD, individual seeds')
    ax[0,1].set(xlabel='Training interval',ylabel='Validation accuracy (%)',title='Validation accuracy (3 seeds)')
    ax[1,0].set(xlabel='Training interval',ylabel='Validation cross-entropy',title='Validation loss (3 seeds)')
    ax[1,1].set(xlabel='Training interval',ylabel='Mean actual updates / interval',title='Actual updates: 500-interval windows')
    for axis in ax.flat:
        axis.grid(alpha=.2)
    ax[0,1].legend();ax[1,1].legend()
    fig.suptitle('E17a · 8 residual blocks · W3/A8/ReLU · b=128 · 12,000 intervals')
    fig.savefig(root/'comparison.png',dpi=180)
    fig.savefig(root/'comparison.svg')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
