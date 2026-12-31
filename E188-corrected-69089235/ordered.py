import ctypes as ct
from pathlib import Path
import torch
lib=ct.CDLL(str(Path(__file__).with_name('kernels.so')))
lib.cpu.argtypes=[ct.c_void_p]*3+[ct.c_int]*3
lib.cpu.restype=None
lib.gpu.argtypes=lib.cpu.argtypes+[ct.c_void_p]
lib.gpu.restype=ct.c_int

class Dot(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        assert x.dtype==w.dtype==torch.float32 and x.device==w.device
        n,k=x.shape
        m,width=w.shape
        assert 0<k==width<=90 and 0<m<=81 and 0<n*m<2**30
        x,w=x.contiguous(),w.contiguous()
        y=x.new_empty(n,m)
        args=x.data_ptr(),w.data_ptr(),y.data_ptr(),n,k,m
        if x.is_cuda:
            err=lib.gpu(*args,torch.cuda.current_stream(x.device).cuda_stream)
            if err:raise RuntimeError(f'ordered CUDA launch {err}')
        else:lib.cpu(*args)
        ctx.save_for_backward(x,w)
        return y
    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors
        return g@w,g.T@x

linear=Dot.apply

def norm(x):
    # Fixed balanced reduction. Same derivatives as the original RMS.
    a=x.square()
    while a.shape[-1]>1:
        if a.shape[-1]%2:a=torch.nn.functional.pad(a,(0,1))
        a=a[...,::2]+a[...,1::2]
    b=a/torch.full_like(a,x.shape[-1])+1e-8
    if b.is_cuda:return x/torch.sqrt(b)
    # CPU here is inference-only. Avoid the approximate vector sqrt path.
    import numpy as np
    assert not b.requires_grad
    return x/torch.from_numpy(np.sqrt(b.numpy()))
