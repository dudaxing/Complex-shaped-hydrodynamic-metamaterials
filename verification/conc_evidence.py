"""Check published evidence in a source archive, including the executable analysis and field arrays."""
import argparse
import hashlib
import json

from .conc_inputs import DATA, ROOT, ARCHIVE, PRODUCTION

STORE = DATA/"conc3d"
FILE = STORE/"evidence.json"


def fingerprint(paths):
    out = {}
    for p in paths:
        raw = p.read_bytes()
        if p.suffix in (".csv", ".json", ".py"):
            raw = raw.replace(b"\r\n", b"\n")
        out[p.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return out


def evidence():
    from .conc_ledger import SIGNATURE, EARLY, RUNNER
    from .conc_batch import extended, archived, independent_blank

    jobs = list(extended())
    records = [p for p in STORE.iterdir()
               if p.is_file() and p.suffix in (".csv", ".npz", ".json", ".png") and p != FILE]
    extra = [DATA/"cad_p0/cad_delivery_regression.json", DATA/"cad_reconfirm.json",
             DATA/"robust_40mm_metrics.json", DATA/"robust_40mm_layouts.npz",
             ROOT/"reproduction/geometry.py", DATA.parent/"neighbor_fields.py",
             DATA.parent/"neighbor_schur.py", ROOT/"reproduction/em_solver.py"]
    return dict(archive=ARCHIVE, cad_production=PRODUCTION, cad_evidence="43668d68d486363f3f09e12f133659674fb05229",
                flow_sha256=SIGNATURE, early_driver_sha256=EARLY, driver_sha256=RUNNER,
                support=dict(total=len(jobs), fresh=sum(not archived(j) or independent_blank(j) for j in jobs),
                             two_rhs=True, integrated_3d=sum(bool(j[-1]) for j in jobs),
                             planar=sum(j[-1] == 0 for j in jobs)),
                sha256=fingerprint(sorted(records+extra+list(DATA.parent.glob("conc_*.py")))))


def main(write=False):
    if write:
        FILE.write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8", newline="\n")
    record = json.loads(FILE.read_bytes())
    current = evidence()
    if record != current:
        x, y = record["sha256"], current["sha256"]
        diff = sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k))
        raise ValueError(f"Evidence mismatch {diff}")
    print(f"Verified {len(current['sha256'])} fingerprints", current["support"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
