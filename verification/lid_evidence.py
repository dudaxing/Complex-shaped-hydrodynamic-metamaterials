"""Freeze optimization inputs before promotion, then fingerprint numerical records."""
import argparse
import json
from .stop_study import digest
from . import lid_mac as lm, lid_model as md, lid_risk as rk, lid_study as study

BASE="96d634a16c5d0cf0f393af7c7bbdf7866f87175a"
INPUTS=("mac","model","search","batch")
UPSTREAM="restore_evidence.json"


def protocol(root=lm.DATA):
    return dict(base=BASE,arms=md.ARMS,primary=["adaptive","strict","joint"],starts=md.rb.CENTERS,
                legacy=study.LEGACY,historical=lm.baseline(),meshes=lm.GRIDS,states=study.me.PANEL,
                prefix=study.me.KNOWN,blocks=study.me.BLOCKS,warm=rk.WARM,level=rk.LEVEL,trials=rk.TRIALS,
                seed=rk.SEED,bill={a:rk.bill(a) for a in md.ARMS},rise=lm.RISES,gap=lm.GAPS,
                kappa=study.bd.STRESS,nominees=4,finalists=1,width=md.rs.WIDTH,radii=md.rs.RADII,
                routes={d:md.reference(d)[2] for d in lm.DEVICES},modes=study.MODES,spaces=study.SPACES,
                tolerance=study.TOL,epsilon=study.EPS,upstream=digest(root/UPSTREAM),
                generation={s:digest(root.parent/("lid_"+s+".py")) for s in INPUTS})


def records(root=lm.DATA):
    previous=json.loads((root/UPSTREAM).read_text(encoding="utf8"))
    for k in ("data","code"):
        for name,h in previous[k].items():
            f=(root if k=="data" else root.parent)/name
            if digest(f)!=h:
                raise ValueError(f"Upstream change: {f}")
    if json.loads((root/"lid_protocol.json").read_text(encoding="utf8"))!=json.loads(json.dumps(protocol(root))):
        raise ValueError("Recheck protocol")
    inputs=[f for f in sorted(root.glob("lid_*")) if f.name!="lid_evidence.json"
            and f.suffix in (".csv",".npz",".json")]
    code=[f for f in sorted(root.parent.glob("*.py")) if f.name.startswith(("lid_","plot_lid","test_lid"))]
    return dict(base=BASE,data={p.name:digest(p) for p in [*inputs,root/UPSTREAM]},
                code={p.name:digest(p) for p in code})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",action="store_true")
    args=p.parse_args()
    record=protocol() if args.protocol else records()
    path=lm.DATA/("lid_protocol.json" if args.protocol else "lid_evidence.json")
    path.write_text(json.dumps(record,sort_keys=True,indent=2)+"\n",encoding="utf8",newline="\n")
