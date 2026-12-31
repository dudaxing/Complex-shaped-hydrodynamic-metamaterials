"""Paired MAC ablation. The interface exponential is removed only for S.

Use run(root,cases) in the isolated solver tree. The standard Z1 archive is
never a valid reduced result. Replay and comparisons can run from main.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import conc_ledger as ledger
from . import gap_jobs as jobs
from .conc_inputs import ARCHIVE, KEYS
from .neighbor_fields import geometry_id


MESHES = (10, 16)
KEEP = (0, 1, 3)
METHOD = "mac_no_interface_exp"
LEVEL = -101


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _fingerprint():
    # The command driver and all result validators appear above this literal
    # boundary. Downstream table formatting has no bearing on the solve.
    raw = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    code = raw.split(b"\n# END OF SOLVER DRIVER\n")[0]
    runner = _digest(code)
    adapter = _digest(Path(jobs.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return dict(base_signature=ledger.SIGNATURE, base_runner=ledger.RUNNER,
                runner=runner, adapter=adapter,
                signature=_digest((ledger.SIGNATURE+ledger.RUNNER+adapter+runner).encode()))


def reduced_profile(original, gap=.2, level=1, n=48, depth=2.):
    """Restrict the original lower and upper Galerkin arrays simultaneously."""
    if (gap, level, n, depth) != (.2, 1, 48, 2.):
        raise ValueError("Only S160, D1600 and the parent Z1 profile are allowed")
    c, layers = original(gap, level, n, depth)
    if len(c) != 4 or len(layers) != 2:
        raise ValueError("Unexpected parent modes")
    out = []
    for w, f, df, primitive, projection in layers:
        r = projection[np.ix_(KEEP, KEEP)]
        out.append((w, f[list(KEEP)], df[list(KEEP)], primitive[list(KEEP)], r))
    c = c[list(KEEP)]
    if not (np.allclose(c, [4/3, 2*(1+np.exp(-16))-(1-np.exp(-16))/4, 2*.2/3],
                        rtol=1.e-13, atol=0.)
            and all(np.max(abs(c@layer[-1])) < 1.e-13 for layer in out)
            and np.all(out[0][1][-1] == 0.) and np.all(out[1][1][-1] > 0.)):
        raise ArithmeticError("Incorrect column restriction or top bubble")
    return c, out


def _name(d, v, m):
    return "reduced_"+jobs.label(*jobs.job(d, v, m, "S"))


def _require(ok, msg):
    if not ok:
        raise ValueError(f"Reduced MAC identity or diagnostics: {msg}")


def _check(meta, fields, pressure, d, v, m, key):
    identity = dict(**_fingerprint(), archive=ARCHIVE, level=LEVEL, device=d,
                    variant=v, mesh=m, gap_um=160, depth_um=1600, key=key,
                    label=_name(d, v, m), method=METHOD, keep=list(KEEP), origin="fresh_reduced")
    _require(all(meta[k] == x for k, x in identity.items()), (d, v, m))
    # Check diagnostics in their original units. Never admit a reduced solve
    # under the conventional MAC signature.
    _require(meta["sha256"] == ledger.digest(fields) and
             meta["pressure_sha256"] == ledger.digest(pressure), "field digests")
    ledger._array(fields, (50, 50, 2, 2), "flux")
    ledger._array(pressure, (50, 50, 2), "pressure")
    K = fields.mean((0, 1))
    _require(np.max(abs(K-K.T)) < 1.e-9 and np.linalg.eigvalsh(K)[0] > 0., "reciprocity")
    _require(0 <= meta["work_residual"] < 1.e-8 and meta["ordering"] in ("native", "reverse")
             and meta["ndof"] > 0 and meta["stored_nnz"] > 0 and meta["seconds"] > 0, "work")
    for axis in "xy":
        _require(0 <= meta["residual_"+axis] < 1.e-7 and 0 <= meta["flux_"+axis] < 1.e-8
                 and 0 < meta["vertical_energy_"+axis] < 1 and meta["vertical_rms_"+axis] > 0
                 and meta["upper_"+axis] > 0 and meta["over_tip_"+axis] > 0, axis)


def read(path, d, v, m, key):
    _require(path.name == _name(d, v, m)+".npz", path)
    with np.load(path, allow_pickle=False) as f:
        _require(sorted(f.files) == ["fields", "meta", "pressure"], "schema")
        meta, fields, pressure = json.loads(str(f["meta"])), f["fields"], f["pressure"]
    _check(meta, fields, pressure, d, v, m, key)
    return meta, fields, pressure


def _one(root, d, v, m, reverse):
    from . import lid_full as flow

    dst = root/"reduced"/(_name(d, v, m)+".npz")
    if dst.exists():
        raise FileExistsError(dst)
    key = geometry_id(*jobs.inputs(root, d, v))
    job = jobs.job(d, v, m, "S")
    original = flow.profile
    calls = []

    def wrap(*args, **kwargs):
        calls.append(1)
        return reduced_profile(original, *args, **kwargs)

    with TemporaryDirectory(dir=dst.parent) as work:
        folder = Path(work)
        if (d, v) not in KEYS:
            source = root/f"beam_{d}.npz"
            shutil.copyfile(source, folder/source.name)
        with patch.object(flow, "profile", wrap):
            jobs.run_one(folder, *job, reverse=reverse)
        _require(calls == [1], "profile replacement")
        row, u, p = ledger._fresh(folder/(jobs.label(*job)+".npz"), job)
        _require(row["signature"] == ledger.SIGNATURE and row["runner"] == ledger.RUNNER
                 and row["key"] == key and (row["device"], row["variant"], row["mesh"],
                 row["depth_um"], row["gap_um"], row["level"]) == job, "driver or layout")
        row.update(_fingerprint(), archive=ARCHIVE, method=METHOD, level=LEVEL, keep=list(KEEP),
                   origin="fresh_reduced", label=_name(d, v, m))
        _check(row, u, p, d, v, m, key)
        temp = folder/dst.name
        np.savez_compressed(temp, fields=u, pressure=p, meta=json.dumps(row, allow_nan=False))
        read(temp, d, v, m, key)
        temp.replace(dst)


def run(root, cases, meshes=MESHES, threads=3):
    """Run one fresh factorization per subprocess in the prepared archive."""
    root = Path(root).resolve()
    folder = root/"reduced"
    folder.mkdir(exist_ok=True)
    env = dict(os.environ, MKL_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS="1", MKL_DYNAMIC="FALSE")
    src = Path(__file__).resolve().parent
    if not (src/"lid_full.py").exists():
        src = root.parent/"core"/"verification"
    _require((src/"lid_full.py").is_file() and (src/"gap_mode.py").is_file(), "use isolated solver tree")
    cases = tuple(cases)
    for m in meshes:
        for d, v in cases:
            k = _name(d, v, m)
            dst = folder/(k+".npz")
            key = geometry_id(*jobs.inputs(root, d, v))
            if not dst.exists():
                print("start", k, flush=True)
                cmd = [sys.executable, "-B", "-u", "-m", "verification.gap_mode",
                       str(root), d, v, str(m)]
                with (folder/(k+".log")).open("a") as log:
                    proc = subprocess.run(cmd, env=env, cwd=src.parent, stdout=log, stderr=log)
                    if proc.returncode and not dst.exists():
                        proc = subprocess.run(cmd+["reverse"], env=env, cwd=src.parent, stdout=log, stderr=log)
                    proc.check_returncode()
            row, _, _ = read(dst, d, v, m, key)
            print("ok", k, row["seconds"], flush=True)


if __name__ == "__main__":
    _one(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:] == ["reverse"])

# END OF SOLVER DRIVER


def _indicators(row):
    from .gap_model import feature, metrics
    from .gap_mechanism import _state

    state = _state(row)
    d = row["device"]
    result = {k: float(x) for k, x in metrics(feature(d, row["u"], row["blank"]), d).items()}
    np.testing.assert_allclose([state.G, state.b], [result["G"], result["b"]], atol=2.e-13, rtol=1.e-11)
    return state, result


def _growth(a, b, strict=True):
    delta = (a-b).mean((0, 1))
    eig = np.linalg.eigvalsh((delta+delta.T)/2)
    _require(not strict or eig[0] >= -1.e-10, ("loss of nested mobility", eig))
    return [float(x) for x in eig]


def _effect(nominal, full, u, blank, paired=True):
    from .gap_mechanism import _step, _regions

    d = full["device"]
    core = _regions(d)[0]
    reduced = dict(device=d, u=u, blank=blank, A=u[core].mean(0), B=blank[core].mean(0))
    _, n = _indicators(nominal)
    src, a = _indicators(full)
    alt, b = _indicators(reduced)
    parts = _step(alt, src)
    result = dict(device=d, tag=full["tag"], variant=full["variant"], key=full["key"],
                  mesh=full["mesh"], reuses_nominal_sha256=ledger.digest(nominal["u"]),
                  full_sha256=ledger.digest(full["u"]), reduced_sha256=ledger.digest(u))
    for k in ("G", "b", "F", "E", "J", "L"):
        result[k+"_N"] = n[k]
        result[k+"_full"] = a[k]
        result[k+"_reduced"] = b[k]
        result[k+"_shift"] = a[k]-b[k]
    result.update(D_full=n["G"]-a["G"], D_reduced=n["G"]-b["G"], D_shift=b["G"]-a["G"])
    np.testing.assert_allclose([parts["D"], parts["db"]], [result["D_shift"], result["b_shift"]],
                               rtol=1.e-10, atol=2.e-13)
    for q in ("D", "db"):
        for split in ("core", "bg", "rim", "bulk"):
            result[q+"_shift_"+split] = float(parts[q+"_"+split])
    for name in ("u", "blank"):
        for change, x, y in (("add_mode", full, reduced), ("open_gap", reduced, nominal)):
            lo, hi = _growth(x[name], y[name], strict=paired or change == "open_gap")
            result[change+"_"+name+"_min"] = lo
            result[change+"_"+name+"_max"] = hi
    return result


def _contrast(effect, nrow, srow):
    _, n = _indicators(nrow)
    _, s = _indicators(srow)
    out = {k: effect[k] for k in ("device", "variant", "tag", "key", "mesh")}
    out.update(P=nrow["mesh"], G_N_fit=n["G"])
    for k in ("D", "F", "b", "G", "E", "L"):
        x = n["G"]-s["G"] if k == "D" else s[k]
        a, b = effect[k+"_full"], effect[k+"_reduced"]
        out[k+"_fit"] = x
        out[k+"_full_minus_fit"] = a-x
        out[k+"_mode_shift"] = a-b
        out[k+"_reduced_minus_fit"] = b-x
        out[k+"_abs_improvement"] = abs(a-x)-abs(b-x)
    for k in ("full", "reduced"):
        out["D_"+k+"_rel_fit"] = out["D_"+k+"_minus_fit"]/out["D_fit"] if abs(out["D_fit"]) > 1e-12 else ""
    return out


def _contrasts(effects, index, partial):
    from .gap_mechanism import PAIRS

    grouped = {}
    cross, rank = [], []
    for e in effects:
        d, m, v = e["device"], e["mesh"], e["variant"]
        grouped.setdefault((d, m), {})[v] = e
        for p in (3, 4):
            rows = [index.get(("fit", d, v, p, s)) for s in ("N", "S")]
            if None in rows:
                _require(partial, ("missing fitted comparison", d, v, p))
                continue
            cross.append(_contrast(e, *rows))
    for (d, m), rows in sorted(grouped.items()):
        for v, ref in PAIRS:
            if v not in rows or ref not in rows:
                _require(partial, (d, m, v, ref))
                continue
            for k in ("D", "F", "b", "G", "E", "L"):
                a, b = (rows[v][k+"_"+model]-rows[ref][k+"_"+model] for model in ("full", "reduced"))
                rank.append(dict(device=d, mesh=m, variant=v, reference=ref, quantity=k,
                                 full=a, reduced=b, shift=a-b, sign_flip=int(a*b < 0.)))
    return cross, rank


def _index(rows, layouts, partial):
    index, tags = {}, {}
    for r in rows:
        d, v, tag, m = r["device"], r["variant"], r["tag"], r["mesh"]
        if r["scenario"] not in ("N", "S") or r["level"] != 1:
            continue
        if v not in ("cad", "fab", "new"):
            continue
        key = KEYS[d, v] if v in ("cad", "fab") else layouts[d][tag][0]["key"]
        _require(r["key"] == key and (tag == v if v != "new" else (d, tag) not in KEYS),
                 ("changed control or promoted candidate", d, v))
        _require(tags.setdefault((d, v), (tag, key)) == (tag, key), (d, v))
        k = r["method"], d, v, m, r["scenario"]
        _require(k not in index, k)
        index[k] = r
    if not partial:
        _require(set(tags) == {(d, v) for d in jobs.DEVICES for v in ("cad", "fab", "new")},
                 "expected paired layouts")
    return index, tags


def tables(root, rows, layouts, partial=False, meshes=MESHES):
    """Replay short160 only. The nominal fields come from the full reference rows."""
    folder = Path(root)/"reduced"
    index, tags = _index(rows, layouts, partial)
    cost, effects, expected = [], [], set()
    for m in meshes:
        records = {}
        for (d, v), (tag, key) in [(("uniform", "bg"), ("bg", KEYS["uniform", "bg"])),
                                   *sorted(tags.items())]:
            path = folder/(_name(d, tag, m)+".npz")
            expected.add(path.name)
            if partial and not path.exists():
                continue
            info, x, _ = read(path, d, tag, m, key)
            records[d, v] = x
            cost.append(dict(info, keep=" ".join(map(str, info["keep"])), role=v,
                             npz_sha256=_digest(path.read_bytes())))
        for d, v in sorted(tags):
            a = records.get((d, v))
            b = records.get(("uniform", "bg"))
            n, f = [index.get(("mac", d, v, m, s)) for s in ("N", "S")]
            if a is None or b is None or n is None or f is None:
                _require(partial, (d, v, m))
                continue
            effects.append(_effect(n, f, a, b))
    if not partial:
        _require({p.name for p in folder.glob("*.npz")} == expected, "extra ablation files")
    cross, rank = _contrasts(effects, index, partial)
    return dict(mode_cost=cost, mode_effect=effects, mode_cross=cross, mode_rank=rank)
