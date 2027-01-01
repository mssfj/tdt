"""Frozen E71 functions with dependency wiring and CPU exact integer product fallback."""
import torch
import torch.nn.functional as F
from matched import OFF,SHAPES,matrices
from historical_a8 import encode_activation,decode_activation
def quant(x):return decode_activation(*encode_activation(x,'a8'))
def norm(x):return x/torch.sqrt(x.square().mean(-1,keepdim=True)+1e-8)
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
        a=q.reshape(-1,q.shape[-1])
        product=torch.mm(a.to(torch.bfloat16),cm[i].T,out_dtype=torch.float32) if q.is_cuda else a.float()@cm[i].float().T
        return product.view(*q.shape[:-1],cm[i].shape[0])*(qs*ss[i])
    if layer==0:h=output;start=0
    elif layer%2:
        b=(layer-1)//2;h=t['residuals'][b]+.5*lin(activate(output,kind),layer+1);start=b+1
    else:
        b=(layer-2)//2;h=t['residuals'][b]+.5*output;start=b+1
    for b in range(start,7):h=h+.5*lin(activate(lin(norm(h),1+2*b),kind),2+2*b)
    return lin(norm(h),15)

