"""Match full-device fields to locked CAD jobs and the pinned historical controls.

collect() reads fresh npz files from a single results directory. Archived controls
are fetched by exact Git commit and validated before being reused or compared.
admit() also works on published ledger rows in shallow checkouts.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .conc_batch import archived, label
from .conc_inputs import ARCHIVE, KEYS, ROOT

SIGNATURE = "7a703db72953e9321a7de39519e43d2459e468ff3b53876317e9cb85d0c6668f"
# The second driver equilibrates the planar solve. The 3D formulation is unchanged.
EARLY = "1b0946cfb8823bcb69bf3f1ad2b8d24475393c56c3a58f5df5f3aeaf1ba7fe72"
RUNNER = "bd482c42b41981215d1eccfc3aa295ca35f4202f4982bebf889e9d84614946c8"
COSTS_SHA = "85d752bf39b26baf9ade56bf8794ef877de62e28d05447df968a560c8dc44eb9"
STATE = ("flux", "vertical_rms", "vertical_energy", "upper", "over_tip")
DIAGNOSTICS = tuple(f"{k}_{j}" for j in "xy" for k in ("residual", *STATE))
BASE = ("device", "variant", "mesh", "gap_um", "level", "depth_um", "label", "key",
        "signature", "ordering", "sha256", "pressure_sha256", "ndof", "stored_nnz",
        "seconds", "peak_mib", "sealed", "refinements", *DIAGNOSTICS)
COLUMNS = (*BASE, "origin", "runner", "runtime", "work_residual")
INTS = ("mesh", "gap_um", "level", "depth_um", "ndof", "stored_nnz", "sealed", "refinements")
REAL = ("seconds", "peak_mib", "work_residual", *DIAGNOSTICS)
SCALARS = ("device", "variant", "key", "mesh", "depth_um", "gap_um", "level", "signature",
           "archive", "sealed", "runner", "runtime", "ordering", "ndof", "nnz", "peak",
           "refinements", "seconds")


def require(ok, msg):
    if not ok:
        raise ValueError(f"Invalid concentrator result: {msg}")


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def _job(job):
    d, v, m, t, g, z = job
    require((d, v) in KEYS and all(isinstance(n, (int, np.integer)) for n in (m, t, g, z))
            and m >= 4 and 0 <= g < t and z in (0, 1, 2, 3) and (z or not g)
            and (not z or t in (1600, 1600+g) or archived(job)), job)
    return label(*job)


def _numbers(row):
    require(set(row) == set(COLUMNS), "unexpected or missing ledger column")
    q = {k: row[k] for k in COLUMNS}
    for k in INTS + REAL:
        if q[k] != "":
            require(isinstance(q[k], (float, int, str, np.number)), k)
            value = float(q[k])
            require(math.isfinite(value) and (k not in INTS or value.is_integer()), k)
            q[k] = int(value) if k in INTS else value
    return q


def _array(a, shape, name):
    require(isinstance(a, np.ndarray) and a.dtype.kind == "f" and a.dtype.itemsize == 8
            and a.shape == shape and np.isfinite(a).all(), name)


def admit(job, row, a, p=None):
    """Validate one typed or CSV record and the two actual arrays. No Git or solver required."""
    k = _job(job)
    d, v, m, t, g, z = job
    r = _numbers(row)
    expected = dict(device=d, variant=v, label=k, key=KEYS[d, v], mesh=m, depth_um=t,
                    gap_um=g, level=z, signature=SIGNATURE)
    require(all(r[field] == value for field, value in expected.items()), f"{k} identity")
    require(r["ordering"] in ("native", "reverse") and (z or r["ordering"] == "native"), k)
    fresh = r["origin"] == "fresh"
    if fresh:
        require(r["runner"] == RUNNER or (r["runner"] == EARLY and (m, z) == (8, 1)),
                f"{k} unknown driver")
        require(isinstance(r["runtime"], str), k)
        env = json.loads(r["runtime"])
        require(isinstance(env, dict) and all(isinstance(env.get(s), str) and env[s]
                for s in ("python", "os", "scipy", "numpy", "shapely", "pypardiso")), k)
    else:
        require(r["origin"] == "archive" and archived(job) and r["runner"] == r["runtime"] == "",
                f"{k} illegal reuse")
    for name in ("ndof", "stored_nnz", "seconds", "peak_mib"):
        require(r[name] != "" and r[name] > 0, f"{k} {name}")
    for name in ("sealed", "refinements"):
        require((r[name] != "" and r[name] >= 0) if (z or fresh) else r[name] == "", f"{k} {name}")
    w = r["work_residual"]
    require((w != "" and 0 <= w < 1e-8) if z and fresh else w == "", f"{k} dissipation")
    _array(a, (50, 50, 2, 2), k)
    require(r["sha256"] == digest(a), f"{k} flux hash")
    mean = a.mean(axis=(0, 1))
    require(np.max(np.abs(mean-mean.T)) < 1e-9 and np.linalg.eigvalsh(mean)[0] > 0,
            f"{k} reciprocity or passivity")
    if z:
        _array(p, (50, 50, 2), k+" pressure")
        require(r["pressure_sha256"] == digest(p), f"{k} pressure hash")
    else:
        require(p is None and r["pressure_sha256"] == "", f"{k} unexpected pressure")
    for axis in "xy":
        res = r["residual_"+axis]
        require(res != "" and 0 <= res < 1e-7, f"{k} residual {axis}")
        values = [r[s+"_"+axis] for s in STATE]
        if not z:
            require(values == [""]*len(STATE), f"{k} unexpected 3D diagnostics")
            continue
        flux, rms, energy, upper, tip = values
        require("" not in values and 0 <= flux < 1e-8 and rms > 0 and 0 < energy < 1,
                f"{k} integrated continuity or vertical state {axis}")
        require((upper == tip == 0) if not g else (upper > 0 and tip > 0), f"{k} gap {axis}")


def _fresh(path, job):
    k = label(*job)
    z = job[-1]
    with np.load(path, allow_pickle=False) as f:
        names = {*SCALARS, "fields", "residuals"}
        if z:
            names.update((*STATE, "work_residual", "pressure"))
        require(len(f.files) == len(names) and set(f.files) == names, f"{k} npz schema")
        r = {}
        for name in SCALARS + (("work_residual",) if z else ()):
            value = f[name]
            require(value.ndim == 0, f"{k} {name}")
            r[name] = value.item()
        require(r.pop("archive") == ARCHIVE, f"{k} archive")
        a, p = f["fields"], f["pressure"] if z else None
        r.update(label=k, sha256=digest(a), pressure_sha256=digest(p) if z else "",
                 stored_nnz=r.pop("nnz"), peak_mib=r.pop("peak"), origin="fresh")
        r.setdefault("work_residual", "")
        for name in ("residual", *STATE):
            diagonal = name in ("upper", "over_tip")
            if name == "residual" or z:
                values = f["residuals" if name == "residual" else name]
                _array(values, (2, 2) if diagonal else (2,), k+" "+name)
            for j, axis in enumerate("xy"):
                if not z and name != "residual":
                    r[name+"_"+axis] = ""
                else:
                    r[name+"_"+axis] = values[j, j] if diagonal else values[j]
    return _numbers(r), a, p


def _controls(requests):
    def read(filename):
        ref = f"{ARCHIVE}:verification/data/lid_full_{filename}"
        return subprocess.check_output(["git", "show", ref], cwd=ROOT)

    raw = read("costs.csv")
    require(hashlib.sha256(raw).hexdigest() == COSTS_SHA, "archive ledger hash")
    table = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    items = {r["label"]: r for r in table}
    require(len(items) == len(table) and tuple(table[0]) == BASE, "archive labels or schema")
    out = {}
    with np.load(io.BytesIO(read("fields.npz")), allow_pickle=False) as f:
        for job in requests:
            k = label(*job)
            require(k in items and k in f and ((k+"__p" in f) == bool(job[-1])), k)
            q = dict(items[k], origin="archive", runner="", runtime="", work_residual="")
            out[k] = (_numbers(q), f[k], f[k+"__p"] if job[-1] else None)
    return out


def _repeat(k, new, old):
    def relative(a, ref):
        den = np.linalg.norm(ref)
        require(den > 0, k)
        err = float(np.linalg.norm(a-ref) / den)
        require(err < 1e-8, f"{k} repeat difference {err}")
        return err

    r, a, p = new
    q, b, y = old
    require(r["ndof"] == q["ndof"] and r["stored_nnz"] == q["stored_nnz"], f"{k} dimensions")
    return dict(label=k, field_relative=relative(a, b), pressure_relative=relative(p, y) if p is not None else "",
                fresh_sha256=r["sha256"], archive_sha256=q["sha256"],
                fresh_pressure_sha256=r["pressure_sha256"], archive_pressure_sha256=q["pressure_sha256"])


def collect(root, jobs, partial=False):
    """Return flux/pressure bank, uniform ledger and all fresh vs archival repeats.

    A corrupt fresh file never falls back to the archive. Partial mode only skips
    missing new jobs, not malformed files or unverified historical controls.
    """
    root = Path(root)
    jobs = list(jobs)
    require(len({_job(j) for j in jobs}) == len(jobs), "duplicate job")
    controls = [j for j in jobs if archived(j)]
    old = _controls(controls) if controls else {}
    bank, ledger, repeats = {}, [], []
    for job in jobs:
        k = label(*job)
        path = root / (k+".npz")
        if k in old:
            admit(job, *old[k])
        if path.is_file():
            picked = _fresh(path, job)
            admit(job, *picked)
            if k in old:
                repeats.append(_repeat(k, picked, old[k]))
        elif k in old:
            picked = old[k]
        elif partial:
            continue
        else:
            raise FileNotFoundError(path)
        r, a, p = picked
        ledger.append(r)
        bank[k] = a
        if p is not None:
            bank[k+"__p"] = p
    return bank, ledger, repeats
