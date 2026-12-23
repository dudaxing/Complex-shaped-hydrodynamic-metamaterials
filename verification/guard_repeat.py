"""Check one independent M40 validation repeat per device against the locked MAC ledger."""
from pathlib import Path
import argparse
import numpy as np
from .guard_model import PRIORITY
from .fab_generate import load
from .fab_mac import pending, location
from .fab_panel import DATA, read, write_table

STATE = "mix_minus_1560_0"


def compare(root, repeated_checks=()):
    reference = {r["device"]: r for r in read(DATA/"guard_mac.csv") if r["mesh"] == "40"
                 and r["role"] == "checks" and r["state"] == STATE}
    layouts = load(DATA/"guard_winners.npz")
    rows = []
    for d in PRIORITY:
        key = d, "robust"
        folder = root/("checks" if d in repeated_checks else "repeat")
        if pending(folder, {key: layouts[key]}, (40,), (STATE,)):
            raise FileNotFoundError(d)
        ref = reference[d]
        with np.load(location(folder, 40, STATE, key)) as f:
            for k in ("key", "field_sha256", "identity", "ndof", "nnz", "sealed"):
                if str(f[k].item()) != ref[k]:
                    raise ArithmeticError("Repeat mismatch: "+d+" "+k)
            if float(f["seconds"]) == float(ref["seconds"]):
                raise ArithmeticError("Reused run instead of independent repeat")
            rows.append(dict(device=d, mesh=40, state=STATE, key=ref["key"],
                             field_sha256=f["field_sha256"].item(), seconds=f["seconds"].item(),
                             initial_seconds=ref["seconds"], peak_mib=f["peak_mib"].item(),
                             residual_x=f["residuals"][0], residual_y=f["residuals"][1],
                             ndof=ref["ndof"], nnz=ref["nnz"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--from-checks", nargs="+", choices=PRIORITY, default=(),
                        help="Only if a retried validation replaced its cache after recording the first ledger")
    a = parser.parse_args()
    write_table(DATA/"guard_repeat.csv", compare(a.root.resolve(), a.from_checks))
