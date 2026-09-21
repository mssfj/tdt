"""Permit small independent-guard CE increases with a fixed probability scale."""
import math

def accept_guard(delta,temperature,u):
    assert temperature>=0 and 0<=u<1
    if not math.isfinite(delta):return False
    if delta<0:return True
    if temperature==0:return False
    if u==0:return True
    return math.log(u)<-delta/temperature
