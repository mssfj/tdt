"""Fixed forward-only coordinate schedules, independent of validation."""
def layer_schedule(mode):
    if mode=='cyclic':return list(range(16))
    if mode=='reverse':return list(reversed(range(16)))
    if mode=='head_interleave':return [l for hidden in range(15) for l in [hidden,15]]
    raise ValueError(mode)
