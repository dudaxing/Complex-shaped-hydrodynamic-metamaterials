"""Enriched two-slab verification. Independent cache namespace and result ID."""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import eigh

from . import gap_tipfit as gt


LEVEL = 101
METHOD = "fit_with_interface_exp"
MESHES = (3,)


def _vertical(z, t=2., gap=.2):
    z = np.asarray(z, dtype=float)
    f, df, j = gt._vertical(z, t, gap, 1)
    h, r = t-gap, 10.
    u = (z-h)/gap
    ex, e0 = np.exp(r*(z-h)), np.exp(-r*h)
    d = 1-e0
    a = np.where(z < h, (ex-e0)/d, 1-u)
    b = np.where(z < h, r*ex/d, -1/gap)
    integral = np.where(z < h, ((ex-e0)/r-z*e0)/d,
                        1/r-h*e0/d+gap*(u-u*u/2))
    return tuple(np.insert(x, 2, y, axis=0) for x, y in ((f, a), (df, b), (j, integral)))


@lru_cache(None)
def modes(t, gap, level):
    if (t, gap, level) != (2., .2, LEVEL):
        raise ValueError("Expected enriched S160 only")
    x, w = np.polynomial.legendre.leggauss(64)
    z = np.r_[(1+x)*(t-gap)/2, t-gap+(1+x)*gap/2]
    weight = np.r_[w*(t-gap)/2, w*gap/2]
    f, df, j = _vertical(z)
    ends = _vertical([0., t-gap, t])[2]

    def gram(a):
        return (a*weight)@a.T

    # Only the three through modes mix. Preserve the sheet support of mode 3.
    M, K = gram(f), gram(df)
    V = np.zeros((4, 4))
    _, V[:3, :3] = eigh(K[:3, :3], M[:3, :3])
    V[-1, -1] = 1/np.sqrt(M[-1, -1])
    H, Kz = V.T@M@V, V.T@K@V
    c = V.T@ends[:, -1]
    R = np.vstack((np.eye(3), -c[:-1]/c[-1]))
    W = gram(V.T@j)
    lam, Q = eigh(R.T@H@R, R.T@W@R)
    beta = R@Q
    tip = beta.T@V.T@ends[:, 1]
    for a, b in ((H[:3, :3], np.eye(3)), (Kz[:3, :3], np.diag(np.diag(Kz[:3, :3]))),
                 (c@beta, np.zeros(3)), (beta.T@W@beta, np.eye(3)),
                 (beta.T@H@beta, np.diag(lam))):
        np.testing.assert_allclose(a, b, atol=2.e-10, rtol=2.e-12)
    if min(lam) <= 0 or min(np.linalg.eigvalsh(H)) <= 0 or np.linalg.norm(tip) < 1.e-8:
        raise ArithmeticError("Singular enriched modes")
    return dict(H=H, K=Kz, c=c, lam=lam, beta=beta, tip=tip, rotation=V)


def _fingerprint():
    def source(path):
        return Path(path).read_bytes().replace(b"\r\n", b"\n")
    driver = source(__file__).split(b"\n# END OF SOLVER DRIVER\n")[0]
    return dict(archive=gt.gf.ARCHIVE, rich_sha256=gt.gf._sha(driver),
                source_sha256=gt.gf._sha(source(gt.__file__)),
                base_sha256=gt.gf._sha(source(gt.gf.__file__)))


def _name(d, v, p):
    return f"rich_{d}_{v}_P{p}_Z{LEVEL}"


def _trace(n, q):
    return (n+1)*(11*(4*q*n+1-n)+4*(2*q*n+1-n))


def solve(d, sid, params, P, *, budget=3., cache=None):
    """Use a serial process. Only the basis callback is temporarily replaced."""
    with patch.object(gt, "modes", modes):
        x, info = gt.solve(d, sid, params, P, level=LEVEL, budget=budget, cache=cache)
    info.update(rich_sha256=_fingerprint()["rich_sha256"], method=METHOD,
                velocity_fields=11, pressure_fields=4)
    if info["trace_dof"] != _trace(len(sid), P):
        raise ArithmeticError("Unexpected number of trace variables")
    return x, info


def read(path, d, v, p, key):
    label = _name(d, v, p)
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"meta", "fields"}:
            raise ValueError("Unexpected archive schema")
        x, r = data["fields"], json.loads(str(data["meta"]))
    expected = dict(**_fingerprint(), label=label, device=d, variant=v, key=key, method=METHOD,
                    phase=0, chord=.012, mesh=p, level=LEVEL, depth_um=1600, gap_um=160,
                    trace_dof=_trace(50, p), velocity_fields=11, pressure_fields=4,
                    field_sha256=gt.gf._sha(x.astype("<f8", copy=False).tobytes()))
    if (path.name != label+".npz" or any(r[k] != a for k, a in expected.items())
            or x.shape != (50, 50, 2, 2) or x.dtype != np.float64 or not np.isfinite(x).all()):
        raise ValueError("Wrong enriched layout, solver or archive")
    avg = x.mean((0, 1))
    eig = np.linalg.eigvalsh(.5*(avg+avg.T))
    tests = (*r["residuals"], r["local_res"], r["asym"], r["reciprocity"])
    if not (len(tests) == 5 and all(0 <= e < 1.e-7 for e in tests)
            and min(r["tip_trace_rms"]) > 0 and min(r["min_quality"], r["sheet_min_quality"]) > 0
            and r["dof"] > r["trace_dof"] and r["sheet_triangles"] > r["triangles"] > 0
            and np.linalg.norm(avg-avg.T) < 1.e-7*np.linalg.norm(avg)
            and 0 < eig[0] <= eig[1] < 2/3 and r["seconds"] > 0):
        raise ValueError("Enriched solve failed diagnostics")
    return r, x


def run(root, cases, meshes=MESHES):
    from .gap_jobs import inputs
    from .neighbor_fields import geometry_id

    root = Path(root).resolve()
    folder = root/"rich"
    folder.mkdir(exist_ok=True)
    cases = tuple(cases)
    for p in meshes:
        cache = {}
        for d, v in cases:
            label = _name(d, v, p)
            path = folder/(label+".npz")
            arrays = inputs(root, d, v)
            key = geometry_id(*arrays)
            if not path.exists():
                print("start", label, flush=True)
                x, info = solve(d, *arrays, p, cache=cache)
                info.update(label=label, variant=v)
                if key != info["key"]:
                    raise ValueError("Enriched geometry changed")
                tmp = path.with_suffix(".pending.npz")
                np.savez_compressed(tmp, fields=x, meta=json.dumps(info, allow_nan=False))
                tmp.replace(path)
            info, _ = read(path, d, v, p, key)
            print("ok", label, info["dof"], round(info["seconds"], 1), info["residuals"], flush=True)


# END OF SOLVER DRIVER


def _cross(effect, mac_n, mac_s, mac_effect):
    from .gap_mode import _indicators

    _, n = _indicators(mac_n)
    _, s = _indicators(mac_s)
    out = {k: effect[k] for k in ("device", "variant", "tag", "key", "paired_mesh")}
    out.update(mesh=mac_s["mesh"], P=effect["mesh"], mac_reduced_available=int(mac_effect is not None))
    for k in ("D", "G", "F", "b", "E", "J", "L"):
        m = n["G"]-s["G"] if k == "D" else s[k]
        a, b = effect[k+"_full"], effect[k+"_reduced"]
        out[k+"_mac"] = m
        out[k+"_fit"] = b
        out[k+"_rich"] = a
        out[k+"_mac_minus_fit"] = m-b
        out[k+"_mac_minus_rich"] = m-a
        out[k+"_fit_shift"] = a-b
        out[k+"_abs_improvement"] = abs(m-b)-abs(m-a)
        if mac_effect is None:
            for field in ("reduced_minus_fit", "mac_shift", "interaction"):
                out[k+"_"+field] = ""
        else:
            np.testing.assert_allclose(mac_effect[k+"_full"], m, rtol=1.e-12, atol=2.e-14)
            r = mac_effect[k+"_reduced"]
            out[k+"_reduced_minus_fit"] = r-b
            out[k+"_mac_shift"] = m-r
            out[k+"_interaction"] = (m-r)-(a-b)
            np.testing.assert_allclose(out[k+"_interaction"], (m-a)-(r-b), atol=2.e-14)
    for name in ("fit", "rich"):
        val = out["D_"+name]
        out["D_mac_rel_"+name] = out["D_mac_minus_"+name]/val if abs(val) > 1.e-12 else ""
    return out


def _paired(root, d, tag, p, key, v, partial):
    from .gap_results import read_fit, fit_path, sha, require

    path = root/"rich"/(_name(d, tag, p)+".npz")
    if partial and not path.exists():
        return
    meta, x = read(path, d, tag, p, key)
    job = d, tag, p, "S", 1
    base = fit_path(root, job)
    if partial and not base.exists():
        return
    info, y = read_fit(base, job, key)
    same = meta["mesh_sha256"] == info["mesh_sha256"]
    require(meta["dof"] > info["dof"] and meta["trace_dof"] > info["trace_dof"], path)
    if same:
        require(all(info[k] == meta[k] for k in ("triangles", "sheet_triangles")), path)
    return (dict(meta, role=v, paired_mesh=int(same), base_mesh_sha256=info["mesh_sha256"],
                 base_field_sha256=info["field_sha256"], npz_sha256=sha(path)), x, y)


def tables(root, rows, layouts, partial=False, meshes=MESHES, mode_effects=None):
    """P3 enriched versus original, same-donor M10/M16 vertical controls and M18."""
    from . import gap_mode as gm
    from .gap_mechanism import _regions
    from .gap_results import require

    root = Path(root)
    index, tags = gm._index(rows, layouts, partial)
    if mode_effects is None:
        mode_effects = gm.tables(root, rows, layouts, partial=True)["mode_effect"]
    lookup = {(r["device"], r["variant"], r["mesh"]): r for r in mode_effects}
    cost, effects, cross, expected = [], [], [], set()
    for p in meshes:
        pairs = {}
        for (d, v), (tag, key) in [(("uniform", "bg"), ("bg", gm.KEYS["uniform", "bg"])),
                                   *sorted(tags.items())]:
            expected.add(_name(d, tag, p)+".npz")
            entry = _paired(root, d, tag, p, key, v, partial)
            if entry is not None:
                pairs[d, v] = entry
                cost.append(entry[0])
        for d, v in sorted(tags):
            n, f = [index.get(("fit", d, v, p, s)) for s in ("N", "S")]
            if (d, v) not in pairs or ("uniform", "bg") not in pairs or n is None or f is None:
                require(partial, (d, v, p))
                continue
            a, x, y = pairs[d, v]
            b, blank, base = pairs["uniform", "bg"]
            require(np.array_equal(y, f["u"]) and np.array_equal(base, f["blank"]), f["key"])
            core = _regions(d)[0]
            full = dict(f, u=x, blank=blank, A=x[core].mean(0), B=blank[core].mean(0))
            same = a["paired_mesh"]*b["paired_mesh"]
            effect = gm._effect(n, full, y, base, paired=same)
            effect.update(paired_mesh=same, paired_device=a["paired_mesh"], paired_blank=b["paired_mesh"])
            effects.append(effect)
            for m in (*gm.MESHES, 18):
                ref, src = [index.get(("mac", d, v, m, s)) for s in ("N", "S")]
                if ref is None or src is None:
                    require(partial, (d, v, p, m))
                    continue
                control = lookup.get((d, v, m))
                if control is not None:
                    require((control["tag"], control["key"]) == (f["tag"], f["key"]), f["tag"])
                cross.append(_cross(effect, ref, src, control))
    if not partial:
        require({p.name for p in (root/"rich").glob("*.npz")} == expected, "Extra enriched files")
    _, rank = gm._contrasts(effects, {}, True)
    same = {(e["device"], e["mesh"], e["variant"]): e["paired_mesh"] for e in effects}
    for r in rank:
        r["paired_mesh"] = min(same[r["device"], r["mesh"], r[k]] for k in ("variant", "reference"))
    return dict(rich_cost=cost, rich_effect=effects, rich_cross=cross, rich_rank=rank)
