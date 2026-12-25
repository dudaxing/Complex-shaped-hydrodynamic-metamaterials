"""Archive and independently reconstruct spatial failure checks on M30 through M60."""
import argparse
import hashlib
from itertools import permutations
from pathlib import Path
import numpy as np

from . import active_mac as mac
from .active_model import DATA, EPS, TOL, NEW, equiv, function, rows, scale, write_table, frozen, load
from .fab_panel import read as read_csv
from .neighbor_fields import observation, norms
from .tol_response import MU, PITCH, Q, angle_gain

# Keep the offline audit independent from the geometry engine used during assembly.
REFINED = (50, 60)
CASES = {
    "comp_conc": ("minus2_background", (mac.BG, "inc", "refine", "lead")),
    "comp_rot": ("minus2_gradient", (mac.BG, "inc", "lead", "guard", "refine", "best")),
}

GRIDS = (*mac.MESHES, *REFINED)
POST = tuple("next_"+v for v in NEW)
METRICS = ("b", "F", *mac.fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")


def name(d, v, m):
    return f"{d}__{v}__M{m}"


def requests(root, extra):
    from .stop_high_mac import job
    for d, (s, tags) in CASES.items():
        for m in GRIDS:
            old = m in mac.MESHES and (m == 30 or d == "comp_conc")
            folder = root.parent/"Active1_mac" if old else root
            for v in (*tags, *(POST if m in REFINED else ())):
                pair = extra[d, v[5:]] if v in POST else None
                yield (d, v, m), job(folder, d, v, m, pair), int(not old)


def historical():
    prior = {(q["device"], q["variant"], int(q["mesh"]), q["source"]): q for q in rows("costs")}
    for q in read_csv(DATA/"reserve_critical_mac.csv"):
        if (q["device"], q["state"], q["mesh"]) == ("comp_rot", "minus2_gradient", "40"):
            v = {"adaptive_refine": "best"}.get(q["variant"], q["variant"])
            if v in ("inc", mac.BG, "best"):
                prior["comp_rot", v, 40, q["state"]] = q
    return prior


def pack(root, extra):
    from .stop_high_mac import read
    fields, costs = {}, []
    hist = historical()
    for (d, v, m), req, fresh in requests(root, extra):
        data, meta = read(req)
        old = hist.get((d, v, m, meta["source"]))
        if old and any(meta[key] != old[key] for key in ("key", "map_sha256")):
            raise ValueError("Layout or manufacturing perturbation changed")
        if not fresh and (not old or old["field_sha256"] != meta["field_sha256"]):
            raise ValueError("Changed low-mesh field")
        fields[name(d, v, m)] = data
        costs.append(dict(**meta, new=fresh, repeated=int(fresh and bool(old)),
                          old_field_sha256=old["field_sha256"] if old else ""))
    return fields, costs


def expected_rows(extra):
    digest = hashlib.sha256(mac.identity().encode())
    digest.update(Path(__file__).with_name("stop_high_mac.py").read_bytes().replace(b"\r\n", b"\n"))
    pool = {**frozen(), **load(DATA/"active_shortlist.npz")}
    for d, (s, tags) in CASES.items():
        for m in GRIDS:
            for v in (*tags, *(POST if m in REFINED else ())):
                if v == mac.BG:
                    pair = mac.fp.uniform()
                elif v in POST:
                    pair = extra[d, v[5:]]
                else:
                    pair = pool[d, v]
                meta = dict(source=s, state=s, map_sha256=mac.map_digest(mac.offsets(d, s)),
                            depth_um=1600, drag=3., mesh=m, samples=2880, key=mac.geometry_id(*pair),
                            identity=digest.hexdigest() if m >= 50 else mac.identity())
                yield (d, v, m), meta, int(m >= 50 or (m == 40 and d == "comp_rot"))


def validate(fields, costs, extra):
    # No raw caches or V6 workflow required to audit the published compact responses.
    expected = set()
    hist = historical()
    for ((d, v, m), meta, fresh), ledger in zip(expected_rows(extra), costs, strict=True):
        label = name(d, v, m)
        if label in expected:
            raise ValueError("Duplicate high-mesh witness")
        expected.add(label)
        for k, ref in dict(device=d, variant=v, new=fresh, mesh=m, source=meta["source"],
                           state=meta["state"], identity=meta["identity"], key=meta["key"],
                           map_sha256=meta["map_sha256"]).items():
            if str(ledger[k]) != str(ref):
                raise ValueError(f"Unexpected {k} for {label}")
        s = meta["source"]
        old = hist.get((d, v, m, s))
        if str(ledger["old_field_sha256"]) != (old["field_sha256"] if old else ""):
            raise ValueError("Unmatched historical archive")
        if (int(ledger["repeated"]) != int(fresh and bool(old)) or
                not fresh and (not old or ledger["field_sha256"] != old["field_sha256"])):
            raise ValueError("Incorrect independent calculation count")
        res = np.array([float(ledger["residual_"+j]) for j in "xy"])
        if (res.max() != float(ledger["residual"]) or
                any(float(ledger[k]) != meta[k] for k in ("depth_um", "drag", "samples"))):
            raise ValueError("Invalid solve settings or residuals")
        # Use geometry, process and source metadata fixed by the executable campaign.
        info = {k: float(ledger[k]) for k in ("seconds", "peak_mib", "ndof", "nnz", "sealed")}
        mac.validate(dict(**meta, **info, residuals=res, fields=fields[label],
                          field_sha256=ledger["field_sha256"]), meta)
    if set(fields) != expected or len(costs) != 56:
        raise ValueError("Incomplete measured response bank")


def observe(d, u, background):
    core, _, outer = mac.masks(mac.geometry, d)
    y = norms(observation(u, background, core, outer), mac._goal(d))
    c = np.array(y["C"])
    angle, gain = angle_gain(c)
    f = function(d, y["E"], angle, gain)
    return dict(b=.5*np.hypot(c[0, 0]-c[1, 1], c[0, 1]+c[1, 0]), F=f,
                L=y["L"], E=y["E"], J=y["J"], gain=gain, angle_deg=angle,
                dP_Pa=MU*Q/(PITCH**3*u[..., 0, 0].mean()),
                Cxx=c[0, 0], Cxy=c[0, 1], Cyx=c[1, 0], Cyy=c[1, 1])


def observations(fields, costs):
    keys = {(q["device"], q["variant"], int(q["mesh"])): q["key"] for q in costs}
    historical_points = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r
                         for r in rows("acquired")}
    for r in read_csv(DATA/"reserve_critical.csv"):
        if (r["device"], r["scenario"], r["mesh"]) == ("comp_rot", "minus2_gradient", "40"):
            v = {"adaptive_refine": "best"}.get(r["variant"], r["variant"])
            if v in ("inc", "best"):
                historical_points["comp_rot", v, 40, r["scenario"]] = r
    for d, (s, tags) in CASES.items():
        if mac.process(s)[2:4] != (1600, 0):
            raise ValueError("Expected the fixed 1600 um channel and zero gap")
        for m in GRIDS:
            # Integral of planar mobility through a no-gap 1600 / 800 channel.
            bg = 2*fields[name(d, mac.BG, m)]
            ref = observe(d, 2*fields[name(d, "inc", m)], bg)
            for v in (*tags[1:], *(POST if m in REFINED else ())):
                obs = observe(d, 2*fields[name(d, v, m)], bg)
                key = keys[d, v, m]
                old = historical_points.get((d, v, m, s))
                if old and (old["key"] != key or any(abs(float(old[k])-obs[k]) > 1.e-9 for k in METRICS)):
                    raise ValueError("Unreproducible previous response")
                dl = scale(s)*(obs["L"]-ref["L"])
                df = scale(s)*(equiv(d, obs["F"])-equiv(d, ref["F"]))
                yield dict(device=d, variant=v, mesh=m, key=key, scenario=s, **obs, DL=dl, DF=df,
                           passed=int(max(dl, df) <= EPS+10*TOL), margin=EPS-max(dl, df))


def by_grid(points):
    """Observed extrema and reversals over the measured grids, without extrapolation."""
    for d, (s, tags) in CASES.items():
        for v in (*tags[2:], *POST):
            z = [r for r in points if (r["device"], r["variant"]) == (d, v)]
            grids = REFINED if v in POST else GRIDS
            if tuple(q["mesh"] for q in z) != grids or len({q["key"] for q in z}) != 1:
                raise ValueError("Incomplete or unmatched grid path")
            worst = max(z, key=lambda q: max(q["DL"], q["DF"]))
            changes = np.diff([q["DF"] for q in z])
            yield dict(device=d, variant=v, scenario=s, key=z[0]["key"], grids=len(z),
                       passed=sum(q["passed"] for q in z), worst_grid=worst["mesh"],
                       max_DL=max(x["DL"] for x in z), max_DF=max(x["DF"] for x in z),
                       min_DF=min(x["DF"] for x in z), min_margin=worst["margin"],
                       flip=int(len({q["passed"] for q in z}) > 1),
                       nonmonotone=int(changes.min() < 0 < changes.max()) if len(z) > 2 else "",
                       diff60_50=changes[-1], gap50_60=max(abs(z[-1]["DL"]-z[-2]["DL"]), abs(changes[-1])),
                       hi_pass=int(all(q["passed"] for q in z[-2:])))


def parts(d, fields, v, m):
    core = mac.masks(mac.geometry, d)[0]
    def avg(w):
        return fields[name(d, w, m)][core].mean(axis=0)
    h = avg("inc")
    return h, avg(v)-h, avg(mac.BG)


def value(d, blocks):
    """Signed functional difference when H, X-H and background come from different grids."""
    h, change, b = blocks
    t = np.linalg.inv(b)
    def y(a):
        theta, gain = angle_gain(a@t)
        # E is unused for both of the devices targeted by this refinement.
        return equiv(d, function(d, np.nan, theta, gain))
    return scale(CASES[d][0])*(y(h+change)-y(h))


def decomposition(d, low, high):
    """Average over the six orders of the three exact, finite changes."""
    contrib = np.zeros(3)
    for order in permutations(range(3)):
        current = list(low)
        x = value(d, current)
        for i in order:
            current[i] = high[i]
            y = value(d, current)
            contrib[i] += (y-x)/6
            x = y
    return contrib


def normalized(d, low, high):
    """Repeat the attribution after matched division by each mesh's own background."""
    h0, p0, b0 = low
    h1, p1, b1 = high
    c0, u0 = h0@np.linalg.inv(b0), p0@np.linalg.inv(b0)
    c1, u1 = h1@np.linalg.inv(b1), p1@np.linalg.inv(b1)
    f0, f1 = value(d, low), value(d, high)
    contrast = value(d, [c1, u0, np.eye(2)])-value(d, [c0, u1, np.eye(2)])
    base = .5*(f1-f0+contrast)
    increment = .5*(f1-f0-contrast)

    def bound(x, y):
        if d.endswith("conc"):
            return abs(np.linalg.det(y)-np.linalg.det(x))/(np.sqrt(np.linalg.det(y))+np.sqrt(np.linalg.det(x)))
        def z(c):
            return np.trace(c)+1j*(c[1, 0]-c[0, 1])
        a, b = z(x), z(y)
        if a == 0 or b == 0:
            raise ValueError("Undefined phase")
        return min(2., abs(b-a)/np.sqrt(abs(a)*abs(b)))

    limit = scale(CASES[d][0])*(bound(c0, c1)+bound(c0+u0, c1+u1))
    if abs(f1-f0) > limit+1.e-9:
        raise ArithmeticError("Inconsistent finite function bound")
    return dict(normalized_base=base, normalized_increment=increment, paired_bound=limit)


def effects(points, fields):
    idx = {(q["device"], q["variant"], q["mesh"]): q for q in points}
    for d, (s, tags) in CASES.items():
        for v in (*tags[2:], *POST):
            steps = [(50, 60)] if v in POST else [(30, 40), (40, 50), (50, 60), (30, 60)]
            for m, n in steps:
                b, c = (parts(d, fields, v, grid) for grid in (m, n))
                z = idx[d, v, n]["DF"]-idx[d, v, m]["DF"]
                e = decomposition(d, b, c)
                if not abs(sum(e)-z) < 1.e-9:
                    raise ArithmeticError("Incomplete finite decomposition")
                yield dict(device=d, variant=v, scenario=s, key=idx[d, v, m]["key"],
                           lower=m, higher=n, delta=z, base=e[0], increment=e[1],
                           background=e[2], residual=z-sum(e), **normalized(d, b, c))


def generate(fields, costs, extra):
    validate(fields, costs, extra)
    points = list(observations(fields, costs))
    return dict(points=points, grid=list(by_grid(points)), effects=list(effects(points, fields)))


def release(root, live=None, dest=DATA):
    from .stop_high_campaign import additions
    extra = additions(CASES, live)
    fields, costs = pack(root.resolve(), extra)
    tables = generate(fields, costs, extra)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/"stop_high_fields.npz", **fields)
    for tag, items in dict(costs=costs, **tables).items():
        write_table(dest/f"stop_high_{tag}.csv", items)
    return tables


def replay(dest=DATA):
    extra = load(dest/"stop_shortlist.npz")
    costs = read_csv(dest/"stop_high_costs.csv")
    with np.load(dest/"stop_high_fields.npz", allow_pickle=False) as src:
        fields = dict(src)
    tables = generate(fields, costs, extra)
    for tag, items in tables.items():
        released = read_csv(dest/f"stop_high_{tag}.csv")
        for a, b in zip(items, released, strict=True):
            for k in a:
                if isinstance(a[k], (float, np.floating)):
                    if not abs(a[k]-float(b[k])) < 1.e-9:
                        raise ArithmeticError(f"Changed {tag} {k}")
                elif str(a[k]) != b[k]:
                    raise ValueError(f"Changed {tag} {k}")
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Raw StopHigh directory. Omit for the read-only rerun.")
    p.add_argument("--live", type=Path)
    p.add_argument("--dest", type=Path, default=DATA)
    a = p.parse_args()
    if a.live and not a.root:
        p.error("Live geometries require a raw MAC cache")
    tables = release(a.root, a.live, a.dest) if a.root else replay(a.dest)
    print({k: len(v) for k, v in tables.items()})
