"""E30: exact sequential Oracle losses; never fed back to learning."""
import argparse
import json
import numpy as np
import torch
from experiment_v59 import ROOT, N, SIZES, SHAPES, OFF, setup, datasets, CandidateEvaluator, choose, dump

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--ids',nargs='+',required=True);args=ap.parse_args()
    setup();train,val,oracle=datasets();ox,oy=oracle
    for name in args.ids:
        ck=torch.load(ROOT/'runs'/name/'best.pt',weights_only=False)
        codes,scales=ck['codes'],ck['scales'];gain=ck['config']['gain']
        ev=CandidateEvaluator(128,128,gain)
        exact=CandidateEvaluator(16,256,gain,sequential=True)
        rng=np.random.default_rng(305900+ck['config']['seed']);rows=[]
        for state in range(8):
            ix=rng.choice(N,size=64,replace=False);cur=codes.numpy()[ix];K=64
            edges=np.where(cur[None,:]==0,rng.integers(2,size=(K,64)),np.where(cur[None,:]==-1,0,1))
            phi=2*rng.integers(2,size=(K,64))-1
            target=np.empty((2*K,64),np.int8);target[0::2]=np.where(phi>0,edges,edges-1);target[1::2]=np.where(phi>0,edges-1,edges)
            batches=np.repeat(rng.integers(len(train[0]),size=(K,128)),2,axis=0)
            ls=ev.losses(codes,scales,ix,target,*train,batches);diff=ls[0::2]-ls[1::2]
            scale=max(1e-5,float(np.partition(np.abs(diff),K//2)[K//2]))
            signal=-diff[:,None]*phi/scale
            votes=np.sign(signal)*(rng.random(signal.shape)<np.minimum(np.abs(signal),1))
            cnt=np.stack([(edges==e).sum(0) for e in (0,1)],1)
            c8=np.stack([(votes*(edges==e)).sum(0) for e in (0,1)],1)
            real=np.stack([(signal*(edges==e)).sum(0) for e in (0,1)],1)
            variants={'c8':choose(cur,c8,cnt,8,16,scale),'float':choose(cur,real,cnt,8,16,scale)}
            single=[];meta=[]
            for j in range(64):
                for change in [-1,1]:
                    if -1<=cur[j]+change<=1:
                        c=cur.copy();c[j]+=change;single.append(c);meta.append((j,int(c[j])))
                if cur[j]!=0:
                    c=cur.copy();c[j]=-cur[j];single.append(c);meta.append((j,int(c[j])))
            candidates=np.stack([cur]+list(variants.values())+single)
            sums=np.zeros(len(candidates))
            for st in range(0,len(candidates),16):
                local=candidates[st:st+16];size=len(local)
                padded=np.concatenate([local,np.repeat(local[-1:],16-size,axis=0)])
                for ex in range(0,1024,256):
                    batch=np.tile(np.arange(ex,ex+256),(16,1))
                    sums[st:st+size]+=exact.losses(codes,scales,ix,padded,ox,oy,batch)[:size]/4
            single_delta=sums[3:]-sums[0]
            lookup={(j,t):float(d) for (j,t),d in zip(meta,single_delta)}
            boundaries=[j for j in range(64) if cur[j]!=0]
            flip_only=sum(lookup[(j,0)]>=-1e-5 and lookup[(j,int(-cur[j]))]<-1e-5 for j in boundaries)
            adjacent_deltas=[d for (j,t),d in lookup.items() if abs(t-int(cur[j]))==1]
            for vi,(variant,selected) in enumerate(variants.items()):
                changed=np.where(cur!=selected)[0]
                add=sum(lookup[(int(j),int(selected[j]))] for j in changed)
                delta=float(sums[1+vi]-sums[0])
                regret=[];correct=[]
                for j in range(64):
                    best=min([0.]+[d for (jj,t),d in lookup.items() if jj==j and abs(t-int(cur[j]))==1])
                    chosen=lookup[(j,int(selected[j]))] if selected[j]!=cur[j] else 0.
                    regret.append(chosen-best);correct.append(chosen-best<=1e-5)
                rows.append(dict(snapshot=state,variant=variant,oracle_examples=1024,baseline=float(sums[0]),delta=delta,fires=len(changed),single_delta_sum=add,interaction=delta-add,mean_regret=float(np.mean(regret)),action_accuracy=float(np.mean(correct)),improving_single_fraction=float(np.mean(np.asarray(adjacent_deltas)<0)),boundary_coordinates=len(boundaries),flip_only_improving_coordinates=flip_only,flip_only_improvement_fraction=flip_only/max(1,len(boundaries))))
        dump(ROOT/'diagnostics'/f'E30-{name}.json',dict(source=name,seed=ck['config']['seed'],checkpoint_step=ck['step'],rows=rows,oracle_used_for_updates=False,test_evaluations=0))
        print('E30 COMPLETE',name,flush=True)

if __name__=='__main__':main()
