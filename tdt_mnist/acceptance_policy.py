"""Training-only acceptance policies for discrete candidates."""
def accept_update(mode,selection_delta,guard_delta=None):
    assert mode in ['guarded','selection_only','pooled']
    if not selection_delta<0:return False
    if mode=='selection_only':return True
    assert guard_delta is not None
    return guard_delta<0 if mode=='guarded' else selection_delta+guard_delta<0
