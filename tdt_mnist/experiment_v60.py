"""E31-E33 forward-only diagnostics; no official test access."""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import (HERE, ROOT as OLD, SHAPES, OFF, initial, setup,
    datasets, matrices, forward, norm, quant, choose, dump)
ROOT=HERE/'results/e31-e34-v60-20260916'

def sync(): torch.cuda.synchronize()
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

@torch.no_grad()
def trace(x, mats):
    inputs=[]; outputs=[]; residuals=[]
    def lin(z,i):
        q=quant(z);o=F.linear(q,mats[i]);inputs.append(q);outputs.append(o);return o
    h=lin(x,0)
    for b in range(7):
        residuals.append(h)
        h=h+.5*lin(F.relu(lin(norm(h),1+2*b)),2+2*b)
    logits=lin(norm(h),15)
    return dict(inputs=inputs,outputs=outputs,residuals=residuals,logits=logits)

@torch.no_grad()
def suffix(output,layer,t,mats):
    if layer==15:return output
    if layer==0:h=output; start=0
    elif layer%2:
        b=(layer-1)//2;h=t['residuals'][b]+.5*F.linear(quant(F.relu(output)),mats[layer+1]);start=b+1
    else:
        b=(layer-2)//2;h=t['residuals'][b]+.5*output;start=b+1
    for b in range(start,7):
        h=h+.5*F.linear(quant(F.relu(F.linear(quant(norm(h)),mats[1+2*b]))),mats[2+2*b])
    return F.linear(quant(norm(h)),mats[15])

def state(seed,stage):
    if stage=='initial':
        c,s=initial(seed);return c.cuda(),s.cuda(),dict(id=f'initial-s{seed}',sha256=None)
    ids={'early': 'E25-K256-b128-k16-t16-s0' if seed==0 else f'E29-current-p00-s{seed}',
      'plateau':'E28-final-current-refined-126000-s0' if seed==0 else f'E29-current-p08-s{seed}',
      'ste':f'E24-fixed-s{seed}'}
    p=OLD/'runs'/ids[stage]/'best.pt';ck=torch.load(p,weights_only=False)
    return ck['codes'].cuda(),ck['scales'].cuda(),dict(id=ids[stage],sha256=digest(p),step=ck['step'])

class Meter:
    def __init__(self):self.layer_examples=0;self.full_examples=0
    def add(self,b,l=16):
        self.layer_examples+=b*l
        if l==16:self.full_examples+=b

def loss_changed(mats,layer,base,delta,scale,x,y,meter):
    work=mats.copy();work[layer]=(base+delta)*scale
    meter.add(len(x))
    return F.cross_entropy(forward(x,work,.5),y,reduction='none')

def candidate_scores(mats,layer,base,scale,candidates,x,y,meter):
    return torch.stack([loss_changed(mats,layer,base,d,scale,x,y,meter) for d in candidates])

def projected(base,g,k,pool=None):
    flat=base.flatten();sg=g.flatten()
    costs=torch.stack([torch.where(flat>-1,-sg,torch.inf),torch.where(flat<1,sg,torch.inf)],1)
    if pool is not None:
        mask=torch.ones(len(flat),device='cuda',dtype=torch.bool);mask[pool]=False;costs[mask]=torch.inf
    values,edge=costs.min(1);idx=torch.argsort(values,stable=True)[:k];idx=idx[values[idx]<0]
    d=torch.zeros_like(flat);d[idx]=2*edge[idx].float()-1
    return d.view_as(base)

def make_candidates(base,rng,structured):
    rows,cols=base.shape;out=[torch.zeros_like(base)]
    for j in range(16):
        if structured:
            if j%2:idx=rng.integers(rows)*cols+rng.choice(cols,8,False)
            else:idx=rng.choice(rows,8,False)*cols+rng.integers(cols)
        else:idx=rng.choice(base.numel(),8,False)
        direction=rng.choice([-1.,1.],len(idx))
        for sign in [1,-1]:
            d=torch.zeros_like(base).flatten();idx=torch.as_tensor(idx,device='cuda');dr=torch.as_tensor(direction*sign,device='cuda',dtype=base.dtype)
            d[idx]=(base.flatten()[idx]+dr).clamp(-1,1)-base.flatten()[idx];out.append(d.view_as(base))
    return out

@torch.no_grad()
def preflight(data):
    c,s=initial(0);c=c.cuda();s=s.cuda();m=matrices(c,s);x,y=data[0][0][:32],data[0][1][:32];t=trace(x,m)
    assert torch.equal(t['logits'],forward(x,m,.5));errors=[]
    for l in range(16):
        assert torch.equal(suffix(t['outputs'][l],l,t,m),t['logits'])
        base=c[OFF[l]:OFF[l+1]].view(SHAPES[l]).float();d=torch.zeros_like(base);d[0,0]=1 if base[0,0]<1 else -1
        actual=m.copy();actual[l]=(base+d)*s[l]
        injected=t['outputs'][l]+F.linear(t['inputs'][l],d*s[l])
        errors.append(float((suffix(injected,l,t,m)-forward(x,actual,.5)).abs().max()))
    # Local linear insertion differs at FP rounding / A8 boundaries; report, do not force exactness.
    z=t['outputs'][15].double();eps=1e-5
    fd=[]
    for j in range(10):
        d=torch.zeros_like(z);d[:,j]=eps
        fd.append((F.cross_entropy(z+d,y,reduction='none')-F.cross_entropy(z-d,y,reduction='none'))/(2*eps))
    exact=z.softmax(-1)-F.one_hot(y,10);err=float((torch.stack(fd,1)-exact).abs().max());assert err<1e-7
    dump(ROOT/'E31-preflight.json',dict(passed=True,reconstruction_layers=16,
      single_change_logits_max_abs=errors,output_sensitivity_max_abs=err,test_evaluations=0))

@torch.no_grad()
def run_unit(seed,stage,layer,repeat,data):
    ident=f'E31-E33-{stage}-l{layer}-r{repeat}-s{seed}';out=ROOT/'diagnostics'/f'{ident}.json'
    if out.exists():return
    rng=np.random.default_rng(600000+seed*10000+['initial','early','plateau','ste'].index(stage)*1000+layer*10+repeat)
    c,s,source=state(seed,stage);m=matrices(c,s);base=c[OFF[layer]:OFF[layer+1]].view(SHAPES[layer]).float();before=c.clone()
    tx,ty=data[0];perm=rng.choice(len(tx),1152,replace=False);x=tx[perm[:1024]];y=ty[perm[:1024]];gx=tx[perm[1024:]];gy=ty[perm[1024:]]
    start=0 if seed==0 else 512;ox,oy=data[2][0][start:start+512],data[2][1][start:start+512]
    pool=rng.choice(base.numel(),64,False);pt=torch.as_tensor(pool,device='cuda')
    proposals=[]
    def save(name,d,meter,seconds,**extra):
        assert bool(((base+d)>=-1).all() and ((base+d)<=1).all() and (d.abs()<=1).all())
        proposals.append((name,d.clone(),dict(proposal_layer_examples=meter.layer_examples,proposal_full_examples=meter.full_examples,proposal_seconds=seconds,**extra)))
    sync();st=time.perf_counter();t=trace(x[:128],m);sync();trace_seconds=time.perf_counter()-st
    for radius in [.01,.05]:
        meter=Meter();meter.add(128);sync();st=time.perf_counter()
        z=t['outputs'][layer];eps=radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
        estimate=torch.zeros_like(z)
        for j in range(16):
            v=torch.as_tensor(rng.choice([-1.,1.],z.shape),device='cuda',dtype=z.dtype)
            lp=F.cross_entropy(suffix(z+eps*v,layer,t,m),y[:128],reduction='none')
            lm=F.cross_entropy(suffix(z-eps*v,layer,t,m),y[:128],reduction='none')
            estimate+=((lp-lm)[:,None]/(2*eps))*v/16
            meter.add(256,15-layer)
        gradient=estimate.T@t['inputs'][layer]/128*s[layer]
        sync();elapsed=time.perf_counter()-st+trace_seconds
        for k in [1,8]:save(f'E31-output-r{radius}-k{k}',projected(base,gradient,k),meter,elapsed,radius=radius,directions=16)
        save(f'E31-output-r{radius}-pool-k8',projected(base,gradient,8,pt),meter,elapsed,radius=radius,directions=16)
    # Standardized C8 fresh-window diagnostic.
    meter=Meter();sync();st=time.perf_counter();cur=base.flatten()[pt].cpu().numpy();edges=np.where(cur[None,:]==0,rng.integers(2,size=(16,64)),np.where(cur[None,:]==-1,0,1));phi=2*rng.integers(2,size=(16,64))-1
    ds=[]
    for j in range(16):
        pair=[]
        for sign in [1,-1]:
            target=np.where(sign*phi[j]>0,edges[j],edges[j]-1);d=torch.zeros_like(base).flatten();d[pt]=torch.as_tensor(target-cur,device='cuda',dtype=base.dtype)
            pair.append(loss_changed(m,layer,base,d.view_as(base),s[layer],x[:128],y[:128],meter).mean())
        ds.append(float(pair[0]-pair[1]))
    ds=np.asarray(ds);scale=max(1e-5,float(np.partition(np.abs(ds),8)[8]));sig=-ds[:,None]*phi/scale;votes=np.sign(sig)*(rng.random(sig.shape)<np.minimum(abs(sig),1));cnt=np.stack([(edges==e).sum(0) for e in [0,1]],1);evi=np.stack([(votes*(edges==e)).sum(0) for e in [0,1]],1)
    target=choose(cur,evi,cnt,4,8,scale);d=torch.zeros_like(base).flatten();d[pt]=torch.as_tensor(target-cur,device='cuda',dtype=base.dtype);sync();save('E31-control-c8',d.view_as(base),meter,time.perf_counter()-st)
    cand=[torch.zeros_like(base)]
    for idx in pool[:16]:
        for sign in [-1,1]:
            d=torch.zeros_like(base).flatten();d[idx]=(base.flatten()[idx]+sign).clamp(-1,1)-base.flatten()[idx];cand.append(d.view_as(base))
    for name,candidates in [('E31-control-direct',cand),('E32-random',make_candidates(base,rng,False)),('E32-structured',make_candidates(base,rng,True))]:
        meter=Meter();sync();st=time.perf_counter();loss=candidate_scores(m,layer,base,s[layer],candidates,x[:128],y[:128],meter);idx=int(loss.mean(1).argmin());sync();save(name,candidates[idx],meter,time.perf_counter()-st)
        if name!='E32-structured':continue
        # Identical candidate set/data for fixed and adaptive B1024.
        meter=Meter();sync();st=time.perf_counter();all_loss=candidate_scores(m,layer,base,s[layer],candidates,x,y,meter);idx=int(all_loss.mean(1).argmin());sync();save('E33-fixed1024',candidates[idx],meter,time.perf_counter()-st)
        meter=Meter();sync();st=time.perf_counter();active=list(range(len(candidates)));history={};counts=[]
        for end in range(128,1025,128):
            ls=candidate_scores(m,layer,base,s[layer],[candidates[i] for i in active],x[end-128:end],y[end-128:end],meter)
            for i,v in zip(active,ls):history[i]=torch.cat([history[i],v]) if i in history else v
            means={i:float(history[i].mean()) for i in active};best=min(active,key=lambda i:means[i]);keep=[]
            for i in active:
                diff=history[i]-history[best];se=float(diff.std(unbiased=True))/end**.5
                if i==0 or means[i]-means[best]<=2*se:keep.append(i)
            active=keep;counts.append(len(active))
            if len(active)==1:break
        idx=min(active,key=lambda i:float(history[i].mean()));sync();save('E33-adaptive',candidates[idx],meter,time.perf_counter()-st,active_counts=counts)
    # Independent diagnosis never enters proposals; guard uses only training examples.
    zero=torch.zeros_like(base);meter=Meter();guard_base=loss_changed(m,layer,base,zero,s[layer],gx,gy,meter);oracle_base=loss_changed(m,layer,base,zero,s[layer],ox,oy,meter)
    records=[]
    for name,d,info in proposals:
        meter=Meter();sync();st=time.perf_counter();gl=loss_changed(m,layer,base,d,s[layer],gx,gy,meter);sync();gs=time.perf_counter()-st
        accepted=bool(gl.mean()<guard_base.mean());ol=loss_changed(m,layer,base,d,s[layer],ox,oy,meter);delta=float((ol-oracle_base).mean());n=int((d!=0).sum())
        records.append(dict(method=name,changed=n,guard_accepted=accepted,guard_train_delta=float((gl-guard_base).mean()),oracle_delta=delta,guarded_oracle_delta=delta if accepted else 0.,guard_seconds=gs,guard_extra_layer_examples=2*128*16,**info,
          changed_indices=torch.where(d.flatten()!=0)[0].cpu().tolist(),changes=d.flatten()[d.flatten()!=0].cpu().tolist()))
    assert torch.equal(c,before)
    dump(out,dict(id=ident,seed=seed,stage=stage,layer=layer,repeat=repeat,source=source,rows=records,test_evaluations=0,oracle_examples=512,oracle_start=start))
    print('COMPLETE',ident,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--repeats',type=int,default=4);ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);setup();data=datasets()
    src=ROOT/'sources';src.mkdir(exist_ok=True)
    for path in [Path(__file__),HERE/'experiment_v59.py',HERE/'E31_E34_V60_PROTOCOL.md']:
        dest=src/path.name
        if dest.exists():assert dest.read_bytes()==path.read_bytes(),'Source changed: create an amendment/run revision'
        else:dest.write_bytes(path.read_bytes())
    dump(ROOT/'manifest.json',dict(seeds=[0,1,2],stages=['initial','early','plateau','ste'],layers=[0,7,14],repeats=4,source_sha256=digest(__file__),test_evaluations=0))
    preflight(data)
    if a.preflight_only:return
    for seed in a.seed:
        for stage in ['initial','early','plateau','ste']:
            for layer in [0,7,14]:
                for repeat in range(a.repeats):run_unit(seed,stage,layer,repeat,data)
    print('REQUESTED DIAGNOSTICS COMPLETE',flush=True)
if __name__=='__main__':main()
