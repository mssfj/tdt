"""Draw a nested candidate with probabilities proportional to exp(-CE/T)."""
import numpy as np

def choose_candidate(losses,temperature,u):
    a=np.asarray(losses,dtype=np.float64)
    assert a.ndim==1 and len(a)>0 and np.isfinite(a).all() and temperature>=0 and 0<=u<1
    if temperature==0:return int(a.argmin())
    if u==0:return 0
    p=np.exp(-(a-a.min())/temperature);p/=p.sum()
    return min(int(np.searchsorted(np.cumsum(p),u,side='right')),len(a)-1)
