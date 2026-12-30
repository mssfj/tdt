import csv,json
import numpy as np
from pathlib import Path
g=json.loads(Path('gate.json').read_bytes())
def first(file):
    with open(file) as f: return [r for r in csv.DictReader(f) if int(r['j'])<36]
ps=first('pairs.csv')
sh=first('probes.csv')
def total(a,k): return sum(int(r[k]) for r in a)
def avg(a,k): return np.mean([float(r[k]) for r in a if r[k]])
print('B and P by arm, initial layers 1/7/13 B, middle/late B')
for k,v in g['initial']['B'].items():
    print(k,v,g['initial']['P'][k],*[l['B'][k] for l in g['layers'].values()],*[l['B'][k] for l in g['parents'][12:]])
print('Rule, mean rho, shared, matched rescue / actual, matched harm / actual, same d / N')
for k in list(g['initial']['B'])[:7]:
    a=[p for p in ps if p['rule']==k]
    print(k,round(avg(a,'rho'),4),*[total(a,t) for t in ['shared','matched_rescue','rescue','matched_harm','harm','equal','total']])
print('Pair method MAE max differences rank changes cutoff swaps tie flips')
for k in ['normal64_full','inject_normal64','proxy_inject','proxy_full']:
    for m in ['raw','clip']:
        a=[p for p in sh if p['pair']==k and p['method']==m]
        print(k,m,avg(a,'mae'),max(float(r['maximum']) for r in a),*[total(a,t) for t in ['different','shift','changed_top','tie_flips']])
print('times per layer', [v['ms'] for v in g['layers'].values()])
print('tau zero',sum(float(r['tau'])==0 for r in first('units.csv')))
