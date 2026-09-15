"""E30: full-training-set endpoint evaluation, after policy/test selection."""
import json
import torch
from experiment_v59 import ROOT,setup,datasets,evaluate,dump

def main():
    assert (ROOT/'FINISHED.json').exists()
    setup();training,_,_=datasets();groups=json.loads((ROOT/'final_selection.json').read_text())['groups']
    names=list(dict.fromkeys([n for ids in groups.values() for n in ids]+[p.parent.name for p in ROOT.glob('runs/E30-warm-*/summary.json')]))
    records=[]
    for name in names:
        out=ROOT/'runs'/name;cfg=json.loads((out/'config.json').read_text());row=dict(id=name,seed=cfg['seed'])
        for kind in ['best','last']:
            ck=torch.load(out/f'{kind}.pt',weights_only=False)
            row[kind]=evaluate(ck['codes'],ck['scales'],training,cfg['gain'])
        if cfg.get('warmstart'):
            ck=torch.load(ROOT/'runs'/cfg['warmstart']/'best.pt',weights_only=False)
            row['initial']=evaluate(ck['codes'],ck['scales'],training,cfg['gain'])
        records.append(row);print('E30 training endpoint',name,row['best'],flush=True)
    dump(ROOT/'E30-training-endpoints.json',dict(evaluation_examples_per_model=50000,rows=records,used_for_training_or_selection=False,test_evaluations=0))

if __name__=='__main__':main()
