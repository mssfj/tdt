"""Plot frozen-final trajectories from recorded validation; no training changes."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_v59 import HERE
fig,axes=plt.subplots(1,2,figsize=(11,4))
for name,root,color in [('E67R2 (completed)','e67r2-v60-20260920','#888888'),('E71','e71-v60-20260920','#165baf')]:
 p=HERE/'results'/root/'trajectories/s0/metrics.csv'
 if not p.exists():continue
 rows=list(csv.DictReader(p.open()));rows=[r for r in rows if r.get('seconds') and r.get('loss') and r.get('accuracy')]
 t=[];acc=[];chosen=[];ce=[];best=float('inf');a=0
 for r in rows:
  loss=float(r['loss'])
  if loss<best-1e-7:best=loss;a=float(r['accuracy'])*100
  t.append(float(r['seconds']));acc.append(float(r['accuracy'])*100);chosen.append(a);ce.append(best)
 axes[0].plot(t,acc,color=color,alpha=.2,linewidth=.7)
 axes[0].plot(t,chosen,color=color,label=name)
 axes[1].plot(t,ce,color=color,label=name)
axes[0].axhline(98.10,color='#bd3322',linestyle='--',label='STE seed 0: 98.10%')
for ax in axes:
 ax.axvline(900,color='#39764b',linestyle=':',label='E71 scheduled late switch')
 ax.set_xlabel('Learning clock (s)');ax.grid(alpha=.2);ax.legend(fontsize=8)
axes[0].set_ylabel('Validation accuracy (%)');axes[0].set_ylim(90,99)
axes[0].set_title('Thick: checkpoint selected by validation CE')
axes[1].set_ylabel('Best validation cross entropy');axes[1].set_yscale('log');axes[1].set_ylim(.045,.5)
axes[1].set_title('Seed 0; same input and inference model')
fig.tight_layout();dest=HERE/'results/e71-v60-20260920/learning-curves.png';fig.savefig(dest,dpi=160);print(dest)
