"""Full empirical-train fit and replayed guard decisions; no new optimization."""
import ast,gc,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import HERE,N,OFF,SHAPES,setup,datasets,matrices,initial,dump
from forward_coordinate_engine_v2 import model_forward,KS
from activation_evaluator import ActivationEvaluator,evaluate_activation
from exact_rerank_v60 import rerank_candidates
ROOT=HERE/'results/e127-v60-20260924'
SOURCES={
 'ste_best':HERE/'results/e23-e30-v59-20260915/runs/E24-fixed-s0/best.pt',
 'e71_best':HERE/'results/e71-v60-20260920/trajectories/s0/best.pt',
 'e71_last':HERE/'results/e71-v60-20260920/trajectories/s0/last.pt',
 'e122_best':HERE/'results/e122-v60-20260921/trajectories/s0/best.pt',
 'e122_last':HERE/'results/e122-v60-20260921/trajectories/s0/last.pt',
 **{f'e126_{m}_last':HERE/f'results/e126-v60-20260924/screen/{m}-s0/last.pt' for m in ['rms','exact_same','exact_independent']}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def key(c,s):return hashlib.sha256(c.cpu().numpy().tobytes()+s.cpu().numpy().tobytes()).hexdigest()
def classify(d):return 'improving' if d < -1e-7 else 'worsening' if d > 1e-7 else 'near_zero'

def freeze():
    ROOT.mkdir(parents=True,exist_ok=False);src=ROOT/'sources';src.mkdir();inputs=ROOT/'inputs';inputs.mkdir()
    todo=[Path(__file__).stem];seen=set()
    while todo:
        n=todo.pop()
        if n in seen:continue
        seen.add(n);p=HERE/(n+'.py');body=p.read_text();(src/p.name).write_text(body)
        for node in ast.walk(ast.parse(body)):
            names=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
            for v in names:
                if v and (HERE/(v.split('.')[0]+'.py')).exists():todo.append(v.split('.')[0])
    for name in ['E127_FIT_GUARD_PROTOCOL.md','MATCHED_STE_LEARNING_RULE_PROTOCOL.md','restored_ste_reference.json']:(src/name).write_bytes((HERE/name).read_bytes())
    refs={}
    for name,p in SOURCES.items():
        (inputs/(name+'.pt')).write_bytes(p.read_bytes());refs[name]=dict(path=str(p),sha256=sha(p),copy=name+'.pt')
    for mode in ['exact_same','exact_independent']:
        p=HERE/f'results/e126-v60-20260924/screen/{mode}-s0/steps.json';(inputs/f'{mode}_steps.json').write_bytes(p.read_bytes());refs[mode+'_steps']=dict(path=str(p),sha256=sha(p),copy=mode+'_steps.json')
    dump(ROOT/'input_hashes.json',refs);dump(ROOT/'source_hashes.json',{p.name:sha(p) for p in src.iterdir()})

class Evaluator:
    def __init__(self,batch):
        self.batch=batch;self.c=torch.zeros(N,dtype=torch.int8,device='cuda');self.s=initial(0)[1].cuda()
        self.x=torch.zeros(batch,90,device='cuda');self.y=torch.zeros(batch,dtype=torch.long,device='cuda')
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.run()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.loss,self.pred=self.run()
    def run(self):
        logits=model_forward(self.x,matrices(self.c,self.s),'relu')
        return F.cross_entropy(logits,self.y,reduction='none'),logits.argmax(-1)
    def full(self,c,s,x,y):
        self.c.copy_(c);self.s.copy_(s);ls=[];pr=[];audited=False
        for start in range(0,len(x),self.batch):
            n=min(self.batch,len(x)-start)
            if n==self.batch:
                self.x.copy_(x[start:start+n]);self.y.copy_(y[start:start+n]);self.graph.replay()
                if not audited:
                    a,b=self.run();assert torch.equal(a,self.loss) and torch.equal(b,self.pred);audited=True
                ls.append(self.loss.cpu().numpy().copy());pr.append(self.pred.cpu().numpy().astype(np.uint8))
            else:
                logits=model_forward(x[start:],matrices(c,s),'relu');ls.append(F.cross_entropy(logits,y[start:],reduction='none').cpu().numpy());pr.append(logits.argmax(-1).cpu().numpy().astype(np.uint8))
        return np.concatenate(ls),np.concatenate(pr)

def stats(ls,pr,labels):return dict(loss=float(ls.astype(np.float64).mean()),accuracy=float(np.mean(pr==labels)),errors=int(np.count_nonzero(pr!=labels)),n=len(labels))

@torch.no_grad()
def main():
    freeze();setup(0);started=time.perf_counter();data=datasets();x,y=data[0];labels=y.cpu().numpy();val_labels=data[1][1].cpu().numpy()
    dump(ROOT/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),numpy=np.__version__,python=sys.version,platform=platform.platform(),data_seconds=time.perf_counter()-started))
    total_start=time.perf_counter();start=time.perf_counter();canonical=Evaluator(256);alternate=Evaluator(8192);select=ActivationEvaluator(7,8192,activation='relu');guard=ActivationEvaluator(2,8192,activation='relu');torch.cuda.synchronize();prep=time.perf_counter()-start
    (ROOT/'evaluations').mkdir();np.save(ROOT/'train_labels.npy',labels);cache={};cache_seconds=0.
    def train_eval(c,s):
        nonlocal cache_seconds
        k=key(c,s)
        if k not in cache:
            if time.perf_counter()-total_start>1800:
                dump(ROOT/'FINAL_STATUS.json',dict(status='incomplete_time_limit',unique_states=len(cache)));raise RuntimeError('Predeclared time limit')
            begin=time.perf_counter();a,p=canonical.full(c,s,x,y);b,q=alternate.full(c,s,x,y)
            result=dict(key=k,canonical=stats(a,p,labels),alternate=stats(b,q,labels),shape_prediction_disagreements=int(np.count_nonzero(p!=q)),max_shape_ce_difference=float(np.max(np.abs(a.astype(np.float64)-b))))
            np.savez_compressed(ROOT/'evaluations'/f'{k}.npz',losses=a,predictions=p,alternate_losses=b,alternate_predictions=q,codes=c.cpu().numpy(),scales=s.cpu().numpy())
            cache[k]=(result,a,p,b,q);cache_seconds+=time.perf_counter()-begin
        return cache[k]
    endpoints=[];fixed=initial(0)[1]
    for name,path in SOURCES.items():
        ck=torch.load(path,map_location='cpu',weights_only=False);c,s=ck['codes'].cuda(),ck['scales'].cuda()
        assert c.numel()==99954 and c.dtype==torch.int8 and bool((c.abs()<=1).all()) and torch.equal(s.cpu(),fixed)
        tr,*_=train_eval(c,s);vl,vp=canonical.full(c,s,*data[1]);v=stats(vl,vp,val_labels);legacy=evaluate_activation(c,s,data[1],'relu')
        assert abs(v['loss']-legacy['loss'])<1e-6 and v['accuracy']==legacy['accuracy']
        assert abs(v['loss']-ck['validation']['loss'])<1e-6 and v['accuracy']==ck['validation']['accuracy']
        np.savez_compressed(ROOT/'evaluations'/f'{name}_validation.npz',losses=vl,predictions=vp,labels=val_labels)
        row=dict(model=name,checkpoint_sha256=sha(path),state_key=tr['key'],train=tr['canonical'],train_alternate=tr['alternate'],validation=v,saved_validation=ck['validation']);endpoints.append(row)
        dump(ROOT/'endpoints.json',endpoints);print('ENDPOINT',name,'train',tr['canonical'],'validation',v,flush=True)
    parent=torch.load(SOURCES['e71_best'],map_location='cpu',weights_only=False);decisions=[];replay_audits=[];eager_audits=[];audited_classes=set()
    for mode in ['exact_same','exact_independent']:
        c=parent['codes'].cuda();s=parent['scales'].cuda();rng=np.random.default_rng(1265000);rows=read(ROOT/'inputs'/f'{mode}_steps.json');out=ROOT/mode;out.mkdir();accepted_deltas=[];max_saved_error=0.;count=0
        for r in rows:
            step=r['step'];l=r['layer'];assert l==(step-1)%16;pi,ri,si,gi=rng.choice(len(x),4*8192,replace=False).reshape(4,8192)
            base=c[OFF[l]:OFF[l+1]];targets,order=rerank_candidates(base,np.array(r['shortlist']),np.array(r['directions']),r['single_losses']);assert order.tolist()==r['reranked_order']
            ls=select.losses(c,s,np.arange(OFF[l],OFF[l+1]),targets.cpu().numpy(),x,y,np.tile(si,(7,1)));err=float(np.max(np.abs(ls.astype(np.float64)-np.array(r['selection_losses']))));assert err<1e-6;max_saved_error=max(max_saved_error,err)
            j=int(ls.argmin());assert KS[j]==r['selected_k'];n=int((targets[j]!=base).sum());assert n==r['selected_changes']
            if n==0:assert not r['accepted'];continue
            gl=guard.losses(c,s,np.arange(OFF[l],OFF[l+1]),torch.stack([base,targets[j]]).cpu().numpy(),x,y,np.tile(gi,(2,1)));err=float(np.max(np.abs(gl.astype(np.float64)-np.array(r['guard_losses']))));assert err<1e-6;max_saved_error=max(max_saved_error,err);assert bool(gl[1]<gl[0])==r['accepted']
            candidate=c.clone();candidate[OFF[l]:OFF[l+1]]=targets[j]
            assert bool((candidate.abs()<=1).all()) and bool(((candidate-c).abs()<=1).all())
            before,bl,bp,bal,bap=train_eval(c,s);after,al,ap,aal,aap=train_eval(candidate,s)
            d=after['canonical']['loss']-before['canonical']['loss'];da=after['alternate']['loss']-before['alternate']['loss'];cls=classify(d);acl=classify(da)
            acceptance='accepted' if r['accepted'] else 'guard_rejected'
            if acceptance not in audited_classes:
                eager_ls=[];eager_pred=[];m=matrices(candidate,s)
                for offset in range(0,len(x),256):
                    logits=model_forward(x[offset:offset+256],m,'relu');eager_ls.append(F.cross_entropy(logits,y[offset:offset+256],reduction='none').cpu().numpy());eager_pred.append(logits.argmax(-1).cpu().numpy())
                err=float(np.max(abs(np.concatenate(eager_ls).astype(np.float64)-al)));assert err<1e-6 and np.array_equal(np.concatenate(eager_pred),ap)
                eager_audits.append(dict(mode=mode,step=step,kind=acceptance,max_error=err));audited_classes.add(acceptance)
            record=dict(mode=mode,step=step,layer=l,selected_k=KS[j],changed_codes=n,accepted=r['accepted'],before_key=before['key'],candidate_key=after['key'],train_delta=d,alternate_train_delta=da,classification=cls,alternate_classification=acl,shape_sensitive=cls!=acl,corrected=int(np.count_nonzero((bp!=labels)&(ap==labels))),broken=int(np.count_nonzero((bp==labels)&(ap!=labels))),selection_delta=float(ls[j])-float(ls[0]),guard_delta=float(gl[1])-float(gl[0]))
            decisions.append(record);dump(out/f'step{step:04d}.json',record);count+=1
            if r['accepted']:c.copy_(candidate);accepted_deltas.append(d)
            if count%8==0:print('GUARD',mode,'evaluated',count,'step',step,flush=True)
        last=torch.load(SOURCES[f'e126_{mode}_last'],map_location='cpu',weights_only=False);assert torch.equal(c.cpu(),last['codes']) and torch.equal(s.cpu(),last['scales'])
        initial_eval=train_eval(parent['codes'].cuda(),s)[0];final_eval=train_eval(c,s)[0];endpoint_difference=final_eval['canonical']['loss']-initial_eval['canonical']['loss'];assert abs(sum(accepted_deltas)-endpoint_difference)<1e-10
        replay_audits.append(dict(mode=mode,steps=len(rows),nonzero_selected=count,accepted=len(accepted_deltas),max_saved_batch_error=max_saved_error,last_codes_match=True,last_scales_match=True,sum_accepted_train_deltas=sum(accepted_deltas),endpoint_train_delta=endpoint_difference,telescoping_error=abs(sum(accepted_deltas)-endpoint_difference)))
        print('REPLAY_COMPLETE',mode,flush=True)
    assert len(decisions)==74 and sum(r['accepted'] for r in decisions)==16
    dump(ROOT/'guard_decisions.json',decisions);dump(ROOT/'evaluation_index.json',{k:v[0] for k,v in cache.items()})
    dump(ROOT/'RUNTIME_AUDIT.json',dict(passed=True,replays=replay_audits,eager_full_train_checks=eager_audits,all_state_first_chunks_graph_eager_exact=True,endpoint_validation_verified=True,source_weights_unchanged=all(sha(Path(v['path']))==v['sha256'] for v in read(ROOT/'input_hashes.json').values())))
    assert read(ROOT/'RUNTIME_AUDIT.json')['source_weights_unchanged']
    dump(ROOT/'FINAL_STATUS.json',dict(status='complete',endpoint_models=8,guard_candidates=74,accepted_candidates=16,rejected_candidates=58,unique_train_states=len(cache),preparation_seconds=prep,train_evaluation_and_save_seconds=cache_seconds,total_seconds=time.perf_counter()-total_start,weight_updates_new=0,replayed_historical_updates=16,validation_model_evaluations=8,validation_verification_passes=8,test_evaluations=0,diagnostic_holdout_evaluations=0))
if __name__=='__main__':main()
