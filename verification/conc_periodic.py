"""Periodic 0.56a square, 1600 um fixed lid. Replay only, no PDE solves."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile

import numpy as np

from .conc_inputs import ARCHIVE, DATA, ROOT

MESHES = (20, 30, 40, 60, 80)
GAPS = (0, 80, 160)
METHODS = ("MAC", "Z1", "Z2", "Z3", "2.5D", "anchor")
SOURCE = DATA/"conc3d"/"periodic_source.json"
TABLE = DATA/"conc3d"/"periodic.csv"
PIN = "ac32870f297704d35e919322b075d5bdbca656fb22606ff0d13acfb79104540a"


def source():
    names = ("lid_local_raw.csv", "lid_local_profiles.npz", "lid_full_periodic.csv")
    scripts = ("lid_local_run.py", "lid_local.py", "tol_geometry.py")
    paths = ["verification/data/"+f for f in names] + ["verification/"+f for f in scripts]
    blob = subprocess.check_output(["git", "archive", "--format=zip", ARCHIVE, *paths], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        raw, profiles, gal, *py = [archive.read(name) for name in paths]
    signature = hashlib.sha256(b"".join(x.replace(b"\r\n", b"\n") for x in py)).hexdigest()
    key = hashlib.sha256(b"\0"+np.asarray([.56, .56]+[0.]*7, dtype="<f8").tobytes()).hexdigest()
    out = {"archive": ARCHIVE, "square": key, "mac_signature": signature,
           "plane": {}, "mac": {}, "galerkin": {}}
    with np.load(io.BytesIO(profiles), allow_pickle=False) as z:
        for q in csv.DictReader(io.StringIO(raw.decode())):
            if q["label"] != "bg":
                continue
            m, g = int(q["m"]), int(q["g"])
            if (q["key"] != key or q["sig"] != signature or not 0 <= float(q["residual"]) <= 5.e-9
                    or not all(0 <= float(q[k]) < 1.e-6 for k in ("rec", "power", "div"))):
                raise ValueError("periodic MAC identity or residual")
            total = [float(q["Q"+j]) for j in ("xx", "xy", "yx", "yy")]
            np.testing.assert_allclose(total, [total[0], 0., 0., total[0]], atol=1.e-11, rtol=0.)
            if g == -1:
                table, label = "plane", str(m)
                if q["gap_nodes"] != "":
                    raise ValueError("unexpected vertical resolution in planar control")
            else:
                table, label = "mac", f"{m}/{g}"
                planes = z[f"bg__{m}__{g}"][:, :4]
                n = m*g//800
                if int(q["gap_nodes"]) != n or planes.shape != (2*m, 4):
                    raise ValueError("3D MAC layers")
                top = [float(q["T"+j]) for j in ("xx", "xy", "yx", "yy")]
                np.testing.assert_allclose(planes.sum(axis=0)/m, total, atol=1.e-12, rtol=0.)
                np.testing.assert_allclose(planes[2*m-n:].sum(axis=0)/m, top, atol=1.e-12, rtol=0.)
            if label in out[table]:
                raise ValueError("duplicate MAC data")
            out[table][label] = total[0]
    for q in csv.DictReader(io.StringIO(gal.decode())):
        label = "/".join(q[k] for k in ("mesh", "gap_um", "level"))
        if (label in out["galerkin"] or not 0 <= float(q["residual"]) < 1.e-7 or
                not 0 <= float(q["backward"]) < 1.e-11):
            raise ValueError("periodic Galerkin record")
        out["galerkin"][label] = float(q["flux"])
    return out


def closure(k, gap):
    """k is depth-averaged. Return the scalar depth-integrated response."""
    alpha = (gap/1600)**3
    return 2*(k+alpha/3*(1-3*k)**2/(1-3*alpha*k))


def rows(data):
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode("ascii")).hexdigest() != PIN:
        raise ValueError("periodic snapshot digest")
    if (data["archive"] != ARCHIVE or set(data["plane"]) != set(map(str, MESHES)) or
            set(data["mac"]) != {f"{m}/{g}" for m in MESHES for g in GAPS} or
            set(data["galerkin"]) != {f"{m}/{g}/{z}" for m in MESHES for g in GAPS for z in (1, 2, 3)}):
        raise ValueError("periodic source coverage")
    for m in MESHES:
        for gap in GAPS:
            mac = data["mac"][f"{m}/{gap}"]
            ans = [mac, *(data["galerkin"][f"{m}/{gap}/{z}"] for z in (1, 2, 3)),
                   closure(data["plane"][str(m)], gap),
                   closure(data["mac"][f"{m}/0"]/2, gap)]
            if not gap:
                zero = ans
            if (not all(0 < v < 2/3 for v in ans) or not ans[1] < ans[2] < ans[3]
                    or gap and not all(v > q for v, q in zip(ans, zero, strict=True))):
                raise ValueError("invalid background fluxes")
            inc = [v/q-1 for v, q in zip(ans, zero, strict=True)]
            for j, name in enumerate(METHODS):
                yield dict(mesh=m, gap_um=gap, method=name, flux=ans[j], delta=ans[j]-zero[j],
                           rel_increment=inc[j], flux_vs_mac=ans[j]/mac-1,
                           increment_vs_mac=inc[j]/inc[0]-1 if gap else "")


def render(data):
    result = list(rows(data))
    out = io.StringIO()
    writer = csv.DictWriter(out, result[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    return out.getvalue()


def verify():
    data = json.loads(SOURCE.read_bytes())
    actual = csv.DictReader(io.StringIO(TABLE.read_text(encoding="utf8")))
    for saved, expected in zip(actual, rows(data), strict=True):
        if saved.keys() != expected.keys():
            raise ValueError("periodic columns")
        for k, v in expected.items():
            if isinstance(v, float):
                np.testing.assert_allclose(float(saved[k]), v, rtol=1.e-11, atol=1.e-14)
            elif str(v) != saved[k]:
                raise ValueError(f"periodic mismatch {k}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--archive", action="store_true")
    args.add_argument("--write", action="store_true")
    options = parser.parse_args()
    if options.write:
        values = source()
        result = render(values)
        SOURCE.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
        TABLE.write_text(result, encoding="utf8", newline="\n")
    current = verify()
    if options.archive and current != source():
        raise ValueError("periodic archive drift")
    print("Verified 90 periodic observations including the diagnostic anchor")
