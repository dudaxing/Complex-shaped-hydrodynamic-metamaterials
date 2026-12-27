"""Throttle full-array jobs on Windows when shared commit headroom is small."""
import ctypes
import os
import time
from .restore_mac import run


def available():
    if os.name!="nt":
        return float("inf")
    class Memory(ctypes.Structure):
        _fields_=[("size",ctypes.c_uint32),("percent",ctypes.c_uint32)]+[
            (k,ctypes.c_uint64) for k in ("ram","free","total","available","address","unused","extended")]
    x=Memory()
    x.size=ctypes.sizeof(x)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):
        raise ctypes.WinError()
    return min(x.free,x.available)/2**30


def solve(job):
    threshold={30:13.,40:17.,50:22.,60:29.}[job[2]["mesh"]]
    while not job[0].exists() and available()<threshold:
        time.sleep(30+os.getpid()%21)
    return run(job)
