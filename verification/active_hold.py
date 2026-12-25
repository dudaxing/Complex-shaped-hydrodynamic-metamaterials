"""Independent, inaccessible-to-search audit batch. Only publish after decision lock."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time
from .active_protocol import HIDDEN, TAGS
from .active_mac import fp, BG, initialize, run, job, observe, read, siblings
from .active_replay import group
from .active_model import DATA, ORDER, MESHES, write_table


def tasks(base,d):
    root = base.with_name(base.name+"_audit")
    pairs = {**group(base,d),(d,BG):fp.uniform()}
    return [job(root,d,v,pairs[d,v],m,s) for s in HIDDEN[d] for v in TAGS for m in reversed(MESHES)]


def compute(base,workers,wait):
    root = base.with_name(base.name+"_audit")
    initialize(root)
    with ProcessPoolExecutor(workers) as pool:
        outstanding = []
        for d in ORDER:
            while not (base/f"frozen_{d}").is_file():
                if not wait:
                    raise FileNotFoundError(d)
                time.sleep(10)
                for f in outstanding:
                    if f.done():
                        f.result()
            outstanding.extend(pool.submit(run,t) for t in tasks(base,d))
        for f in outstanding:
            f.result()
    (root/"done").write_text("checked",encoding="ascii")


def publish(base):
    import hashlib
    import json
    from .active_decision import MODES, SIZE
    from .active_model import rows
    mark=json.loads((base/"locked.json").read_text(encoding="utf8"))
    if (mark!=json.loads((DATA/"active_lock.json").read_text(encoding="utf8")) or
            mark["actions_sha256"]!=hashlib.sha256((DATA/"active_actions.csv").read_bytes()).hexdigest()
            or set(mark["winners"])!=set(MODES)):
        raise ValueError("Complete all policy paths before publishing")
    actions=rows("actions")
    for a in MODES:
        if set(mark["winners"][a])!=set(ORDER):
            raise ValueError("Incomplete decision lock")
        for m in MESHES:
            if sum(int(r["cost"]) for r in actions if r["strategy"]==a and int(r["mesh"])==m)!=SIZE*len(ORDER):
                raise ValueError("Budget not exhausted")
    calls,rows = [],[]
    for d in ORDER:
        jobs = {(q[2]["source"],q[2]["tag"],q[2]["mesh"]):q for q in tasks(base,d)}
        for (src,v,m),q in jobs.items():
            calls.append(read(q)[1])
            if v!=BG:
                for s in siblings(src):
                    rows.append(observe(q,jobs[src,BG,m],s))
    if len(calls)!=192:
        raise ValueError("Missing final observations")
    write_table(DATA/"active_audit_mac.csv",calls)
    write_table(DATA/"active_audit.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--wait",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--publish",action="store_true")
    a=p.parse_args()
    if a.publish:
        publish(a.base.resolve())
    else:
        compute(a.base.resolve(),a.workers,a.wait)
