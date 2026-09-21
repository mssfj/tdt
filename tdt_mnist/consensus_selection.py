"""Select among candidates that improve CE on both training evaluation batches."""
import numpy as np

def select_consensus(a,b,rule):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape and a.ndim==1 and np.isfinite(a).all() and np.isfinite(b).all()
    da=a-a[0];db=b-b[0];valid=(da<0)&(db<0)
    if not valid.any():return 0
    score=(da+db)/2 if rule=='mean' else np.maximum(da,db) if rule=='worst' else None
    assert score is not None
    return int(np.where(valid,score,np.inf).argmin())
