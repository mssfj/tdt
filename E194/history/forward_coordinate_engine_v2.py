"""Rounding-stable code-product proposal surrogate; actual guard remains ordinary FP32."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment_v59 import N,OFF,SHAPES,initial,matrices,norm,quant
from activation_quantization import encode_activation
from experiment_v60 import trace,suffix,sync
KS=[0,1,2,4,8,16,32]

def activate(x,kind):
    if kind=='relu':return F.relu(x)
    if kind=='leaky01':return F.leaky_relu(x,.1)
    if kind=='leaky05':return F.leaky_relu(x,.5)
    if kind=='silu':return F.silu(x)
    raise ValueError(kind)
def model_forward(x,mats,kind='relu'):
    h=F.linear(quant(x),mats[0])
    for b in range(7):h=h+.5*F.linear(quant(activate(F.linear(quant(norm(h)),mats[1+2*b]),kind)),mats[2+2*b])
    return F.linear(quant(norm(h)),mats[15])
def model_trace(x,mats,kind='relu'):
    inputs=[];outputs=[];residuals=[]
    def lin(z,i):
        q=quant(z);o=F.linear(q,mats[i]);inputs.append(q);outputs.append(o);return o
    h=lin(x,0)
    for b in range(7):
        residuals.append(h);h=h+.5*lin(activate(lin(norm(h),1+2*b),kind),2+2*b)
    logits=lin(norm(h),15)
    return dict(inputs=inputs,outputs=outputs,residuals=residuals,logits=logits)
def stable_suffix(output,layer,t,mats,kind='relu',codes=None,scales=None):
    if layer==15:return output
    if codes is None:
        cm=[m.sign().to(torch.bfloat16) for m in mats];ss=[m.abs().max() for m in mats]
    else:
        cm=[codes[OFF[i]:OFF[i+1]].view(shape).to(torch.bfloat16) for i,shape in enumerate(SHAPES)];ss=scales
    def lin(z,i):
        q,qs=encode_activation(z,'a8')
        product=torch.mm(q.reshape(-1,q.shape[-1]).to(torch.bfloat16),cm[i].T,out_dtype=torch.float32)
        return product.view(*q.shape[:-1],cm[i].shape[0])*(qs*ss[i])
    if layer==0:h=output;start=0
    elif layer%2:
        b=(layer-1)//2;h=t['residuals'][b]+.5*lin(activate(output,kind),layer+1);start=b+1
    else:
        b=(layer-2)//2;h=t['residuals'][b]+.5*output;start=b+1
    for b in range(start,7):h=h+.5*lin(activate(lin(norm(h),1+2*b),kind),2+2*b)
    return lin(norm(h),15)

class VectorEngine:
    def __init__(self,layer,batch=128,mode='basis',radius=.05,pool=None,activation='relu'):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        self.activation=activation
        self.layer=layer;self.batch=batch;self.mode=mode;self.radius=radius;d=SHAPES[layer][0]
        self.codes=torch.zeros(N,dtype=torch.int8,device='cuda');self.scales=initial(0)[1].cuda()
        self.x=torch.zeros(batch,90,device='cuda');self.y=torch.zeros(batch,dtype=torch.long,device='cuda')
        self.directions=torch.ones(16,batch,d,device='cuda')
        self.basis=torch.eye(d,device='cuda')[:,None,:]
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.run()
        torch.cuda.current_stream().wait_stream(stream);sync()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,pool=pool):self.output,self.gradient=self.run()
    def run(self):
        l=self.layer;b=self.batch;m=matrices(self.codes,self.scales);t=model_trace(self.x,m,self.activation);z=t['outputs'][l];d=z.shape[-1]
        eps=self.radius*z.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
        dirs=self.basis if self.mode=='basis' else self.directions
        p=dirs.shape[0]
        perturb=eps[None,:,:]*dirs
        outputs=torch.cat([z[None,:,:]+perturb,z[None,:,:]-perturb],0)
        logits=stable_suffix(outputs,l,t,m,self.activation,self.codes,self.scales)
        losses=F.cross_entropy(logits.reshape(-1,10),self.y.repeat(2*p),reduction='none').view(2,p,b)
        directional=(losses[0]-losses[1])/(2*eps.T)
        estimate=directional.T if self.mode=='basis' else (directional[:,:,None]*dirs).mean(0)
        g=(estimate.T@t['inputs'][l]/b*self.scales[l]).flatten();base=self.codes[OFF[l]:OFF[l+1]].float()
        costs=torch.stack([torch.where(base>-1,-g,torch.inf),torch.where(base<1,g,torch.inf)],1)
        values,edge=costs.min(1);ix=torch.argsort(values,stable=True)[:32];direction=(2*edge[ix].float()-1)*(values[ix]<0)
        result=[]
        for k in KS:
            target=base.clone();target.scatter_add_(0,ix[:k],direction[:k]);result.append(target.to(torch.int8))
        return torch.stack(result),g
    def load(self,c,s,x,y,rng):
        self.codes.copy_(c);self.scales.copy_(s);self.x.copy_(x);self.y.copy_(y)
        if self.mode!='basis':self.directions.copy_(torch.from_numpy(rng.choice([-1.,1.],self.directions.shape).astype(np.float32)))
    def propose(self,c,s,x,y,rng):
        self.load(c,s,x,y,rng);self.graph.replay();return self.output
