"""E23-E30: matched 99,954-weight, 16-linear-layer MNIST experiments.

All selection uses validation only. Test is a separate explicit command.
The new NumPy scheduler uses the original legal-edge / C8 rule, with a new RNG.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
from quantizer import encode_activation, decode_activation
from residual_followup_models import ExactIdentitySTE

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'results/e23-e30-v59-20260915'
SHAPES = [(81, 90)] + [(81, 81)] * 14 + [(10, 81)]
SIZES = [math.prod(s) for s in SHAPES]
OFF = np.cumsum([0] + SIZES)
N = int(OFF[-1])


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def setup(seed=0):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.use_deterministic_algorithms(True)


def initial(seed):
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(N, generator=g)
    codes = torch.zeros(N, dtype=torch.int8)
    codes[u < 1/3] = -1
    codes[u >= 2/3] = 1
    scales = torch.tensor([1 / math.sqrt(s[1] * 2/3) for s in SHAPES])
    return codes, scales


def datasets(test=False):
    raw = MNIST(HERE/'data', train=True, download=False)
    ids = torch.randperm(60000, generator=torch.Generator().manual_seed(5900))
    def prepare(ds, index):
        x = F.adaptive_avg_pool2d(ds.data[index].float().unsqueeze(1)/255, (9, 10))
        return ((x-.1307)/.3081).flatten(1).cuda(), ds.targets[index].cuda()
    if test:
        ds = MNIST(HERE/'data', train=False, download=False)
        return prepare(ds, torch.arange(10000))
    result = [prepare(raw, ix) for ix in (ids[5000:55000], ids[:5000], ids[55000:])]
    return result


def quant(x):
    return decode_activation(*encode_activation(x, 'a8'))


from ordered import linear as linear_ordered, norm

def unused_original_norm(x):
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-8)


def forward(x, matrices, gain=1., ste=False):
    def linear(z, i):
        q = quant(z.detach()) if ste else quant(z)
        if ste:
            q = ExactIdentitySTE.apply(z, q)
        return linear_ordered(q, matrices[i])
    h = linear(x, 0)
    for b in range(7):
        h = h + gain * linear(F.relu(linear(norm(h), 1+2*b)), 2+2*b)
    return linear(norm(h), 15)


def matrices(codes, scales):
    return [codes[OFF[i]:OFF[i+1]].view(s).float()*scales[i] for i, s in enumerate(SHAPES)]


@torch.no_grad()
def evaluate(codes, scales, data, gain):
    mats = matrices(codes.cuda(), scales.cuda())
    x, y = data
    total = correct = 0
    for start in range(0, len(x), 256):
        logits = forward(x[start:start+256], mats, gain)
        total += float(F.cross_entropy(logits, y[start:start+256], reduction='sum'))
        correct += int((logits.argmax(-1) == y[start:start+256]).sum())
    return dict(loss=total/len(x), accuracy=correct/len(x), n=len(x))


class STEModel(nn.Module):
    def __init__(self, seed, gain, scale_mode):
        super().__init__()
        codes, scales = initial(seed)
        self.gain, self.scale_mode = gain, scale_mode
        self.register_buffer('scales', scales.cuda())
        self.latent = nn.ParameterList([nn.Parameter(w.cuda()) for w in matrices(codes, scales)])

    def effective(self):
        result, codes, scales = [], [], []
        for i, w in enumerate(self.latent):
            with torch.no_grad():
                alpha = w.abs().mean().clamp_min(1e-8) if self.scale_mode == 'dynamic' else self.scales[i]
                q = (w/alpha).round().clamp(-1, 1)
            result.append(ExactIdentitySTE.apply(w, q*alpha))
            codes.append(q.to(torch.int8).flatten())
            scales.append(alpha)
        return result, torch.cat(codes), torch.stack(scales)

    def forward(self, x):
        return forward(x, self.effective()[0], self.gain, ste=True)


def checkpoint(path, codes, scales, config, step, **extra):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(dict(codes=codes.cpu(), scales=scales.cpu(), config=config, step=step, **extra), temporary)
    temporary.replace(path)


def train_bp(cfg):
    setup(cfg['seed'])
    out = ROOT/'runs'/cfg['id']
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'config.json', cfg)
    (out/'source.py').write_text(Path(__file__).read_text())
    train, val, _ = datasets()
    model = STEModel(cfg['seed'], cfg['gain'], cfg['scale_mode'])
    learning_rate = torch.tensor(cfg['lr'], device='cuda')
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate, capturable=True)
    sx = torch.empty((cfg['batch'], 90), device='cuda')
    sy = torch.empty(cfg['batch'], dtype=torch.long, device='cuda')
    sx.copy_(train[0][:cfg['batch']]); sy.copy_(train[1][:cfg['batch']])
    original = [p.detach().clone() for p in model.parameters()]
    def one():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(sx), sy)
        loss.backward()
        opt.step()
        return loss
    stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): one()
    torch.cuda.current_stream().wait_stream(stream); torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): gl = one()
    with torch.no_grad():
        for p, value in zip(model.parameters(), original): p.copy_(value)
        for state in opt.state.values():
            for value in state.values():
                if torch.is_tensor(value): value.zero_()
    rng = np.random.default_rng(cfg['seed'] + 100000)
    best = float('inf'); best_epoch = 0; stale = 0
    started = time.perf_counter(); updates = 0; losses = []
    with (out/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch','updates','val_loss','val_accuracy','seconds','learning_rate'])
        writer.writeheader()
        for epoch in range(1, cfg['epochs']+1):
            order = rng.permutation(len(train[0]))
            for start in range(0, len(order)-cfg['batch']+1, cfg['batch']):
                ix = torch.from_numpy(order[start:start+cfg['batch']]).cuda()
                sx.copy_(train[0][ix]); sy.copy_(train[1][ix]); graph.replay(); updates += 1
            _, codes, scales = model.effective()
            v = evaluate(codes, scales, val, cfg['gain'])
            if not math.isfinite(v['loss']): raise RuntimeError('nonfinite BP')
            row = dict(epoch=epoch,updates=updates,val_loss=v['loss'],val_accuracy=v['accuracy'],seconds=time.perf_counter()-started,learning_rate=float(learning_rate))
            writer.writerow(row); f.flush(); losses.append(row)
            if v['loss'] < best - 1e-5:
                best = v['loss']; best_epoch = epoch; stale = 0
                checkpoint(out/'best.pt', codes, scales, cfg, epoch, validation=v)
            else: stale += 1
            if stale > 0 and stale % 5 == 0:
                learning_rate.mul_(.5).clamp_(min=1e-5)
            if epoch % 5 == 0: print(cfg['id'], epoch, f"val={v['accuracy']:.4f} loss={v['loss']:.5f}", flush=True)
            if epoch >= 30 and stale >= 20: break
    checkpoint(out/'last.pt', codes, scales, cfg, epoch, latent=model.state_dict(), optimizer=opt.state_dict(), validation=v)
    selected = torch.load(out/'best.pt', weights_only=False)
    verified = evaluate(selected['codes'], selected['scales'], val, cfg['gain'])
    assert abs(verified['loss'] - best) < 1e-7
    dump(out/'summary.json', dict(status='complete',config=cfg,best_validation=verified,best_step=best_epoch,
        final_validation=v,steps=epoch,updates=updates,train_forward_examples=updates*cfg['batch'],
        backward_examples=updates*cfg['batch'],seconds=time.perf_counter()-started,test_evaluations=0))
    print('COMPLETE',cfg['id'],verified,flush=True)


class CandidateEvaluator:
    """Graph/eager share exact BMM kernels. Candidate and eval kernels are audited separately."""
    def __init__(self, p, batch, gain, sequential=False):
        self.sequential=sequential
        self.p, self.batch, self.gain = p, batch, gain
        self.weights = torch.zeros((p, N), device='cuda')
        self.x = torch.zeros((p, batch, 90), device='cuda')
        self.y = torch.zeros((p, batch), device='cuda', dtype=torch.long)
        stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3): self.run()
        torch.cuda.current_stream().wait_stream(stream); torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph): self.output=self.run()

    def run(self):
        if self.sequential:
            outputs=[]
            for j in range(self.p):
                mats=[self.weights[j,OFF[i]:OFF[i+1]].view(shape) for i,shape in enumerate(SHAPES)]
                logits=forward(self.x[j],mats,self.gain)
                outputs.append(F.cross_entropy(logits,self.y[j]))
            return torch.stack(outputs)
        def linear(z,i):
            w=self.weights[:,OFF[i]:OFF[i+1]].view(self.p,*SHAPES[i])
            return torch.bmm(quant(z),w.transpose(1,2))
        h=linear(self.x,0)
        for b in range(7): h=h+self.gain*linear(F.relu(linear(norm(h),1+2*b)),2+2*b)
        logits=linear(norm(h),15)
        return F.cross_entropy(logits.reshape(-1,10),self.y.flatten(),reduction='none').view(self.p,self.batch).mean(-1)

    @torch.no_grad()
    def losses(self, codes, scales, indices, targets, x, y, batches):
        scale_vector=torch.repeat_interleave(scales.cuda(),torch.tensor(SIZES,device='cuda'))
        base=codes.cuda().float()*scale_vector
        self.weights.copy_(base.expand(self.p,-1))
        if indices is not None:
            ix=torch.as_tensor(indices,device='cuda')
            self.weights[:,ix]=torch.as_tensor(targets,device='cuda').float()*scale_vector[ix]
        ix=torch.as_tensor(batches,device='cuda')
        self.x.copy_(x[ix]);self.y.copy_(y[ix]);self.graph.replay()
        result=self.output.cpu().numpy().copy()
        if not np.isfinite(result).all(): raise RuntimeError('nonfinite candidate loss')
        return result


def choose(current, evidence, counts, threshold, k, scale):
    scores=np.full((len(current),2),-np.inf)
    targets=np.zeros((len(current),2),np.int8)
    for edge in (0,1):
        low,high=edge-1,edge
        connected=(current==low)|(current==high)
        direction=np.where(current==low,1,-1)
        support=evidence[:,edge]*direction
        eligible=connected & (support>=threshold)
        scores[:,edge]=np.where(eligible,support*scale/np.maximum(counts[:,edge],1),-np.inf)
        targets[:,edge]=np.where(current==low,high,low)
    edge=scores.argmax(1);best=scores[np.arange(len(current)),edge]
    selected=np.argsort(-best,kind='stable')[:k]
    selected=selected[np.isfinite(best[selected])]
    result=current.copy();result[selected]=targets[selected,edge[selected]]
    return result


def direct_targets(current, full_state=False):
    n=len(current)
    targets=np.tile(current,(2*n+1,1))
    for j in range(n):
        if full_state:
            alternatives=[v for v in (-1,0,1) if v!=int(current[j])]
            targets[2*j+1,j],targets[2*j+2,j]=alternatives
        else:
            targets[2*j+1,j]=max(-1,int(current[j])-1)
            targets[2*j+2,j]=min(1,int(current[j])+1)
    return targets


def train_tdt(cfg):
    setup(cfg['seed'])
    out=ROOT/'runs'/cfg['id'];out.mkdir(parents=True,exist_ok=False)
    dump(out/'config.json',cfg)
    (out/'source.py').write_text(Path(__file__).read_text())
    data,val,_=datasets();x,y=data
    codes,scales=initial(cfg['seed']);start=0;scale=.02
    rng=np.random.default_rng(cfg['seed']+1);bg=np.random.default_rng(cfg['seed']+100000)
    if cfg.get('warmstart'):
        warm=torch.load(ROOT/'runs'/cfg['warmstart']/'best.pt',weights_only=False)
        codes,scales=warm['codes'],warm['scales']
    if cfg.get('resume'):
        ck=torch.load(ROOT/'runs'/cfg['resume']/'last.pt',weights_only=False)
        codes,scales=ck['codes'],ck['scales'];scale=ck['scale'];start=ck['step']
        if cfg.get('resume_best'):
            selected=torch.load(ROOT/'runs'/cfg['resume']/'best.pt',weights_only=False)
            codes,scales=selected['codes'],selected['scales']
        rng.bit_generator.state=ck['rng'];bg.bit_generator.state=ck['batch_rng']
    scale=max(scale,cfg.get('min_signal_scale',1e-5))
    signal_scales=np.full(16,scale)
    if cfg.get('resume') and ck['config'].get('per_layer_signal') and 'signal_scales' in ck:
        signal_scales=np.maximum(ck['signal_scales'],cfg.get('min_signal_scale',1e-5))
    codes=codes.numpy().copy();scale_np=scales.numpy().copy()
    K,b,B=cfg['K'],cfg['b'],cfg['batch'];method=cfg['method']
    if cfg.get('full_batch'):assert method=='direct' and B==len(x)
    p=2*b+1 if method=='direct' else 2*K
    ev=CandidateEvaluator(p,B,cfg['gain'])
    guard=CandidateEvaluator(2,cfg.get('guard_batch',512),cfg['gain'],sequential=True) if cfg.get('guard') or cfg.get('tune_scales') else None
    best=float('inf');best_step=start;total_fires=0;forward_examples=0;forward_count=0
    started=time.perf_counter();history=[];previous=np.zeros(N,np.int8);reverse=0
    full_c=np.zeros((N,2),np.float64);full_count=np.zeros((N,2),np.int32)
    if cfg.get('resume') and cfg.get('retain'):
        full_c=ck['full_c'];full_count=ck['full_count']
    if cfg.get('resume'):
        old=torch.load(ROOT/'runs'/cfg['resume']/'best.pt',weights_only=False)
        v=evaluate(old['codes'],old['scales'],val,cfg['gain'])
        best=v['loss'];best_step=old['step'];checkpoint(out/'best.pt',old['codes'],old['scales'],cfg,best_step,validation=v)
    if not cfg.get('resume'):
        initial_val=evaluate(torch.from_numpy(codes),torch.from_numpy(scale_np),val,cfg['gain'])
        best=initial_val['loss']
        checkpoint(out/'best.pt',torch.from_numpy(codes),torch.from_numpy(scale_np),cfg,0,validation=initial_val)
        dump(out/'initial_validation.json',initial_val)
    with (out/'metrics.csv').open('w',newline='') as f:
        fields=['step','val_loss','val_accuracy','train_probe_loss','fires','total_fires','reverse_updates','mean_abs_y','scale','accepted','seconds','candidate_forwards','forward_examples']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        block_fires=block_abs=block_accepted=0
        for step in range(start+1,start+cfg['steps']+1):
            for schedule in cfg.get('schedule',[]):
                if step>=schedule['step']:
                    cfg['k']=schedule.get('k',cfg['k'])
                    cfg['threshold']=schedule.get('threshold',cfg['threshold'])
            if cfg.get('layerwise'):
                layer=(step-1)%16
                if cfg.get('per_layer_signal'):scale=float(signal_scales[layer])
                ix=rng.choice(int(SIZES[layer]),size=min(b,SIZES[layer]),replace=False)+OFF[layer]
            else:ix=rng.choice(N,size=b,replace=False)
            cur=codes[ix];n=len(ix)
            if method=='direct':
                target=direct_targets(cur,cfg.get('full_state',False))
                batch=np.arange(len(x)) if cfg.get('full_batch') else bg.integers(len(x),size=B)
                batches=np.tile(batch,(p,1))
                losses=ev.losses(torch.from_numpy(codes),torch.from_numpy(scale_np),ix,target,x,y,batches)
                delta=(losses[1:]-losses[0]).reshape(n,2)
                if not cfg.get('full_state'):
                    delta[:,0]=np.where(cur>-1,delta[:,0],np.inf)
                    delta[:,1]=np.where(cur<1,delta[:,1],np.inf)
                edge=delta.argmin(1);values=delta[np.arange(n),edge]
                chosen=np.argsort(values,kind='stable')[:cfg['k']]
                chosen=chosen[values[chosen]<-cfg.get('min_gain',1e-5)]
                local=cur.copy();local[chosen]=target[2*chosen+1+edge[chosen],chosen]
                differences=losses[1:]-losses[0]
            else:
                edges=np.where(cur[None,:]==0,rng.integers(2,size=(K,n)),np.where(cur[None,:]==-1,0,1))
                phi=2*rng.integers(2,size=(K,n))-1
                target=np.empty((2*K,n),np.int8)
                target[0::2]=np.where(phi>0,edges,edges-1)
                target[1::2]=np.where(phi>0,edges-1,edges)
                batches=np.repeat(bg.integers(len(x),size=(K,B)),2,axis=0)
                losses=ev.losses(torch.from_numpy(codes),torch.from_numpy(scale_np),ix,target,x,y,batches)
                differences=losses[0::2]-losses[1::2]
                signal=-differences[:,None]*phi/scale
                counts=np.stack([(edges==e).sum(0) for e in (0,1)],1).astype(np.int32)
                if method=='ridge':
                    design=np.zeros((K,2*n))
                    design[np.arange(K)[:,None],np.arange(n)[None,:]*2+edges]=phi
                    # Ridge in measurement space is stable even if K < number of edges.
                    coef=design.T@np.linalg.solve(design@design.T+cfg.get('ridge',1.)*np.eye(K),-differences)
                    evidence=coef.reshape(n,2)*counts/scale
                    threshold=1e-8
                else:
                    if method=='c8':
                        votes=np.sign(signal)*(rng.random((K,n))<np.minimum(np.abs(signal),1))
                    elif method=='float':votes=signal
                    else:raise ValueError(method)
                    evidence=full_c[ix].copy() if cfg.get('retain') else np.zeros((n,2))
                    if method=='c8':
                        for t in range(K):
                            evidence[np.arange(n),edges[t]]=np.clip(evidence[np.arange(n),edges[t]]+votes[t],-127,127)
                    else:
                        for e in (0,1):evidence[:,e]+=(votes*(edges==e)).sum(0)
                    if cfg.get('retain'):counts+=full_count[ix]
                    threshold=cfg['threshold']
                local=choose(cur,evidence,counts,threshold,cfg['k'],scale)
                if cfg.get('retain'):full_c[ix]=evidence;full_count[ix]=counts
                scale=max(cfg.get('min_signal_scale',1e-5),.9*scale+.1*float(np.partition(np.abs(differences),K//2)[K//2]))
                if cfg.get('per_layer_signal'):signal_scales[layer]=scale
            forward_count+=p;forward_examples+=p*B
            change=local!=cur;proposal=codes.copy();proposal[ix]=local
            accepted=True
            if guard is not None and cfg.get('guard') and change.any():
                gb=bg.integers(len(x),size=guard.batch)
                targets=np.stack([cur,local])
                gl=guard.losses(torch.from_numpy(codes),torch.from_numpy(scale_np),ix,targets,x,y,np.tile(gb,(2,1)))
                accepted=bool(gl[1]<gl[0]-cfg.get('guard_margin',0.))
                forward_count+=2;forward_examples+=2*guard.batch
            if not accepted:proposal=codes.copy();change[:]=False
            changed=ix[change];direction=proposal[changed].astype(int)-codes[changed].astype(int)
            assert np.all((np.abs(direction)>=1)&(np.abs(direction)<=(2 if cfg.get('full_state') else 1))) and np.all(np.abs(proposal)<=1)
            reverse+=int(np.sum(np.sign(previous[changed])==-np.sign(direction)));previous[changed]=direction
            if cfg.get('retain') and not cfg.get('keep_fired'):
                full_c[changed]=0;full_count[changed]=0
            codes=proposal;fires=len(changed);total_fires+=fires;block_fires+=fires
            block_abs+=float(np.abs(differences).mean());block_accepted+=int(accepted and fires>0)
            if cfg.get('tune_scales') and step%20==0:
                layer=int(rng.integers(16));factor=float(np.exp(rng.choice([-1,1])*cfg.get('scale_step',.03)))
                gb=bg.integers(len(x),size=guard.batch)
                sv=np.repeat(scale_np,SIZES);w=codes*sv
                guard.weights.copy_(torch.as_tensor(np.stack([w,w]),device='cuda',dtype=torch.float32))
                guard.weights[1,OFF[layer]:OFF[layer+1]]*=factor
                guard.x.copy_(x[torch.as_tensor(np.tile(gb,(2,1)),device='cuda')]);guard.y.copy_(y[torch.as_tensor(np.tile(gb,(2,1)),device='cuda')])
                guard.graph.replay();gl=guard.output.cpu().numpy()
                if gl[1]<gl[0]:scale_np[layer]*=factor
                forward_count+=2;forward_examples+=2*guard.batch
            if step%500==0 or step==start+cfg['steps']:
                c=torch.from_numpy(codes);s=torch.from_numpy(scale_np)
                v=evaluate(c,s,val,cfg['gain']);tr=evaluate(c,s,(x[:5000],y[:5000]),cfg['gain'])
                row=dict(step=step,val_loss=v['loss'],val_accuracy=v['accuracy'],train_probe_loss=tr['loss'],fires=block_fires,total_fires=total_fires,reverse_updates=reverse,mean_abs_y=block_abs/500,scale=scale,accepted=block_accepted,seconds=time.perf_counter()-started,candidate_forwards=forward_count,forward_examples=forward_examples)
                writer.writerow(row);f.flush();history.append(row)
                if v['loss']<best-1e-7:
                    best=v['loss'];best_step=step;checkpoint(out/'best.pt',c,s,cfg,step,validation=v)
                checkpoint(out/'last.pt',c,s,cfg,step,scale=scale,rng=rng.bit_generator.state,batch_rng=bg.bit_generator.state,full_c=full_c,full_count=full_count,signal_scales=signal_scales,validation=v)
                dump(out/'progress.json',row)
                print(cfg['id'],step,f"val={v['accuracy']:.4f} loss={v['loss']:.5f} fires={block_fires/500:.2f}",flush=True)
                block_fires=block_abs=block_accepted=0
    best_ck=torch.load(out/'best.pt',weights_only=False)
    verified=evaluate(best_ck['codes'],best_ck['scales'],val,cfg['gain'])
    assert abs(verified['loss']-best)<1e-7
    dump(out/'summary.json',dict(status='complete',config=cfg,best_validation=verified,best_step=best_step,final_validation=v,steps=cfg['steps'],end_step=step,total_fires=total_fires,reverse_updates=reverse,
        candidate_forwards=forward_count,train_forward_examples=forward_examples,seconds=time.perf_counter()-started,test_evaluations=0))
    print('COMPLETE',cfg['id'],verified,flush=True)


def preflight():
    setup();ROOT.mkdir(parents=True,exist_ok=True)
    assert N==99954 and len(SHAPES)==16
    train,val,diag=datasets();codes,scales=initial(0)
    bp=STEModel(0,1.,'fixed');x=train[0][:128]
    with torch.no_grad():
        a=bp(x);b=forward(x,matrices(codes.cuda(),scales.cuda()),1.)
        assert torch.equal(a,b)
    z=torch.randn(13,device='cuda',requires_grad=True);q=torch.round(z.detach());g=torch.randn_like(z)
    ExactIdentitySTE.apply(z,q).backward(g);assert torch.equal(z.grad,g)
    rng=np.random.default_rng(5900);current=rng.integers(-1,2,128,dtype=np.int8)
    evidence=rng.integers(-127,128,(128,2));counts=rng.integers(1,128,(128,2))
    from train import select_actions
    local=choose(current,evidence,counts,8,16,.02)
    ref,_=select_actions(torch.from_numpy(current),torch.from_numpy(evidence),torch.from_numpy(counts),torch.arange(128),8,16,.02)
    assert np.array_equal(local,ref.numpy())
    ev=CandidateEvaluator(8,128,1.);ix=rng.choice(N,8,replace=False);targets=np.tile(codes.numpy()[ix],(8,1))
    for j in range(8):targets[j,j]=0 if targets[j,j] else 1
    batch=np.tile(np.arange(128),(8,1))
    t=time.perf_counter();values=ev.losses(codes,scales,ix,targets,*train,batch)
    eager=ev.run().detach().cpu().numpy();assert np.array_equal(values,eager)
    # BMM vs sequential is recorded, never asserted bitwise under A8 rounding.
    sequential=[]
    for j in range(8):
        c=codes.clone();c[ix]=torch.from_numpy(targets[j])
        sequential.append(float(F.cross_entropy(forward(x,matrices(c.cuda(),scales.cuda())),train[1][:128])))
    error=float(np.max(np.abs(values-sequential)))
    assert error<1e-3, error
    dump(ROOT/'E23-preflight.json',dict(passed=True,num_weights=N,linear_layers=16,graph_eager_equal=True,
        bp_tdt_fixed_forward_equal=True,ste_backward_equal=True,selection_reference_equal=True,
        candidate_bmm_vs_sequential_max_loss_error=error,data_sizes=[len(d[0]) for d in (train,val,diag)],test_evaluations=0,
        data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'data/MNIST/raw').glob('*-ubyte')},seconds=time.perf_counter()-t))
    print('PREFLIGHT PASS',error,flush=True)


def test_runs(ids):
    setup();test=datasets(test=True)
    for name in ids:
        out=ROOT/'runs'/name
        if (out/'test.json').exists():raise RuntimeError('test already evaluated '+name)
        ck=torch.load(out/'best.pt',weights_only=False)
        result=evaluate(ck['codes'],ck['scales'],test,ck['config']['gain'])
        dump(out/'test.json',dict(test=result,selected_step=ck['step'],selection='validation loss only',test_evaluations=1))
        summary=json.loads((out/'summary.json').read_text())
        summary.update(test=result,test_evaluations=1)
        dump(out/'summary.json',summary)
        print(name,result,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preflight','run','test'])
    ap.add_argument('--config');ap.add_argument('--ids',nargs='+');args=ap.parse_args()
    if args.action=='preflight':preflight()
    elif args.action=='test':test_runs(args.ids)
    else:
        cfg=json.loads(Path(args.config).read_text())
        if cfg['family']=='bp':train_bp(cfg)
        else:train_tdt(cfg)


if __name__=='__main__':main()
