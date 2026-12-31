"""Forensic replay of the matched CAD/fab concentrator gain reversal.

The high-grid fields are archival open-boundary 2.5D responses. Only the
single-pitch periodic phase probes below require new linear systems.
"""
import argparse
import csv
import hashlib
import io
import math
import subprocess
from fractions import Fraction

import numpy as np
from numpy.polynomial.polynomial import polymul, polysub, polyval
from scipy import sparse
from scipy.ndimage import binary_erosion

from reproduction import geometry
from .cad_layout import _checked_json
from .cad_reconfirm import ARCHIVE, DATA, one, require
from .conc_inputs import case
from .neighbor_fields import geometry_id, masks, norms, observation
from .neighbor_schur import _solve, mac

GOALS = {"circ_conc": 1.5, "comp_conc": math.exp(.5)}
FINE = (50, 60)
GAPS = (0, 20, 40, 80, 160)
OUT = DATA / "conc3d"
METRICS = ("gain", "E", "J", "L", "angle_deg", "dP_Pa")


def close(x, y):
    require(math.isclose(float(x), float(y), rel_tol=2e-10, abs_tol=1e-11), (x, y))


def blob(name):
    return subprocess.check_output(["git", "show", f"{ARCHIVE}:verification/data/{name}"],
                                   cwd=DATA.parents[1])


def records(name):
    return list(csv.DictReader(io.StringIO(blob(name + ".csv").decode("utf-8-sig"))))


def arrays(name):
    return np.load(io.BytesIO(blob(name + ".npz")), allow_pickle=False)


def identities():
    audit = _checked_json("cad_reconfirm.json")
    require(audit["archive_commit"] == ARCHIVE, ARCHIVE)
    keys = {}
    for dev in GOALS:
        d = audit["devices"][dev]
        key = geometry_id(*case(dev, "cad"))
        require(d["key"] == key, dev)
        keys[dev, "cad"] = (d["source_variant"], key)
        keys[dev, "fab"] = ("fab", geometry_id(*case(dev, "fab")))
    return keys


def check_field(x, cost, key):
    digest = hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()
    require(x.shape == (50, 50, 2, 2) and np.isfinite(x).all(), digest)
    require(cost["key"] == key and digest == cost["field_sha256"], key)
    require(cost["depth_um"] == "1600" and float(cost["drag"]) == 3 and
            cost["samples"] == "2880" and 0 <= float(cost["residual"]) < 1e-7, cost)
    close(max(float(cost[k]) for k in ("residual_x", "residual_y")), cost["residual"])
    k = x.mean(axis=(0, 1))
    require(np.linalg.norm(k - k.T) < 1e-9 and np.linalg.eigvalsh(k)[0] > 0 and
            np.linalg.eigvalsh(k)[1] < 1 / 3, k)


def fixed_lid(x, gap_um):
    """Independently regrouped archived closure, depth 1600 / pitch 800."""
    if not 0 <= gap_um < 1600:
        raise ValueError(gap_um)
    g = gap_um / 800
    alpha, k, eye = (g / 2)**3, x.mean(axis=(0, 1)), np.eye(2)
    return (2 * (1-alpha) * x + g**3 / 12 * (eye-3*k)) @ np.linalg.inv(eye-3*alpha*k)


def detroot(a):
    det = np.linalg.det(a)
    require(det > 0 and math.isfinite(det), a)
    return math.sqrt(det)


def measure(u, v, dev):
    core, _, ext = masks(geometry, dev)
    goal = GOALS[dev]
    a, b = (arr[core].mean(axis=0) for arr in (u, v))
    item = norms(observation(u, v, core, ext), goal * np.eye(2))
    c = np.asarray(item.pop("C"))
    gain = detroot(c)
    close(gain, detroot(a)/detroot(b))
    z = .5 * complex(c.trace(), c[1, 0]-c[0, 1])
    anti = .5 * abs(complex(c[0, 0]-c[1, 1], c[1, 0]+c[0, 1]))
    lo, hi = sorted(np.linalg.svd(c, compute_uv=False))
    close(lo, abs(z)-anti)
    close(hi, abs(z)+anti)
    close(item["J"], abs(z-goal)+anti)
    return dict(item, gain=gain, angle_deg=math.degrees(np.angle(z)),
                dP_Pa=.00372 * (1.624e-6 / 60) / ((800e-6)**3 * u[..., 0, 0].mean()),
                Cxx=c[0, 0], Cxy=c[0, 1], Cyx=c[1, 0], Cyy=c[1, 1],
                b=anti, radius=abs(z), sigma_min=lo, sigma_max=hi,
                worst_amplitude=max(hi-goal, goal-lo),
                core_root=detroot(a), background_root=detroot(b))


def det_parts(x0, x1, core):
    """Exact sqrt(det) differences on a partition using the cofactor at the midpoint."""
    a0, a1 = (x[core].mean(axis=0) for x in (x0, x1))
    d0, d1 = detroot(a0), detroot(a1)
    mid = (a0+a1)/2
    cofactor = np.array([[mid[1, 1], -mid[1, 0]], [-mid[0, 1], mid[0, 0]]])
    bulk = binary_erosion(core)  # Four-neighbour, one pitch
    parts = np.array([((x1-x0)[mask]*cofactor).sum() for mask in (core & ~bulk, bulk)])
    parts /= (d0+d1) * core.sum()
    close(sum(parts), d1-d0)
    return d0, d1, parts


def drift(x0, x1, y0, y1, core):
    a0, a1, da = det_parts(x0, x1, core)
    b0, b1, db = det_parts(y0, y1, core)
    numerator = da * (.5/b0 + .5/b1)
    denominator = -db * (.5*a0+.5*a1) / (b0*b1)
    total = numerator + denominator
    close(total.sum(), a1/b1-a0/b0)
    return dict(core_count=int(core.sum()), rim_count=int((core & ~binary_erosion(core)).sum()),
                core_relative=a1/a0-1, background_relative=b1/b0-1,
                core_term=numerator.sum(), bg_term=denominator.sum(),
                rim_term=total[0], bulk_term=total[1], gain_drift=a1/b1-a0/b0)


def channel_polynomials(x, core):
    """det(A+t(I/3-K-A)), det(I-3tK) for exact postprocessing of rounded means."""
    eye = np.eye(2, dtype=object)
    a, k = (np.vectorize(lambda z: Fraction(float(z)), otypes=[object])(v)
            for v in (x[core].mean(axis=0), x.mean(axis=(0, 1))))

    def poly_det(m, n):
        return np.array([m[0, 0]*m[1, 1]-m[0, 1]*m[1, 0],
                         m[0, 0]*n[1, 1]+m[1, 1]*n[0, 0]-m[0, 1]*n[1, 0]-m[1, 0]*n[0, 1],
                         n[0, 0]*n[1, 1]-n[0, 1]*n[1, 0]], dtype=object)

    return poly_det(a, eye*Fraction(1, 3)-k-a), poly_det(eye, -3*k)


def gap_certificate(device, mesh, functions):
    """Exact comparisons over t in [0,1/1000] conditional on the rounded field means."""
    target = Fraction(GOALS[device])
    pc, qc = functions["cad"]
    pf, qf = functions["fab"]
    pb, qb = functions["background"]
    nc, dc = polymul(pc, qb), polymul(qc, pb)
    nf, df = polymul(pf, qb), polymul(qf, pb)

    def bound(poly):
        require(all(isinstance(c, (int, Fraction)) for c in poly), "Inexact coefficient")
        lower = poly[0]-sum(abs(c)*Fraction(1, 1000)**j for j, c in enumerate(poly[1:], 1))
        require(lower > 0, "Polynomial positivity undetermined")
        return float(lower)

    def slope(n, d):
        def derivative(p):
            return np.asarray([k*c for k, c in enumerate(p) if k], dtype=object)
        return bound(polysub(polymul(n, derivative(d)), polymul(d, derivative(n))))

    def sign(nm):
        t = Fraction(nm, 1_600_000)**3
        x, y = (polyval(t, n)/polyval(t, d) for n, d in ((nc, dc), (nf, df)))
        rhs = 4*target**2-x-y
        signed = 4*x*y-rhs**2
        return 1 if rhs <= 0 else (signed > 0)-(signed < 0)

    proof = dict(device=device, mesh=mesh, factors_lb=min(map(bound, (pc, qc, pf, qf, pb, qb))),
                 separation_lb=bound(polysub(polymul(nc, df), polymul(nf, dc))),
                 cad_slope_lb=slope(nc, dc), fab_slope_lb=slope(nf, df))
    lo, hi = 0, 160_000
    require(sign(hi) < 0, "Expected both 160 μm pairs to favour the CAD layouts")
    if sign(lo) < 0:
        return dict(proof, root_lo_nm="", root_hi_nm="")
    while hi-lo > 1:
        mid = (hi+lo)//2
        if sign(mid) > 0:
            lo = mid
        else:
            hi = mid
    require(sign(lo) >= 0 >= sign(hi), "Invalid bracket")
    return dict(proof, root_lo_nm=lo, root_hi_nm=hi)


def panel():
    keys = identities()
    background_key = geometry_id(*case("uniform", "bg"))
    costs, controls, direct, low = map(records, ("restore_costs", "restore_controls",
                                                  "restore_direct", "fab_panel"))
    out, changes, certs = [], [], []
    with arrays("stop_extra_fields") as extra, arrays("restore_nominal_fields") as old, \
            arrays("restore_fab_fields") as ref:
        for dev, goal in GOALS.items():
            core = masks(geometry, dev)[0]
            functions = {m: {} for m in FINE}
            for variant in ("cad", "fab"):
                tag, key = keys[dev, variant]
                pairs = {}
                for m in (30, 40, *FINE):
                    meta = dict(device=dev, mesh=m, variant=variant, key=key)
                    if m in FINE:
                        args = dict(device=dev, mesh=m, source="nominal")
                        b = one(costs, **args, variant="background")
                        r = one(costs, **args, variant=tag)
                        require(r["map_sha256"] == b["map_sha256"], args)
                        y = extra[f"circ_conc__nominal__background__{m}"]
                        if variant == "fab":
                            x = ref[f"{dev}__fab__{m}"]
                        elif dev == "circ_conc":
                            x = extra[f"{dev}__nominal__{tag}__{m}"]
                        else:
                            x = old[f"{dev}__{tag}__{m}"]
                        check_field(x, r, key)
                        check_field(y, b, background_key)
                        functions[m][variant] = channel_polynomials(x, core)
                        functions[m]["background"] = channel_polynomials(y, core)
                    for gap in GAPS:
                        s = "nominal" if gap == 0 else f"short{gap}"
                        condition = dict(device=dev, mesh=m, scenario=s, key=key)
                        if variant == "cad":
                            original = one(direct, **condition, source="nominal", variant=tag)
                        elif m not in FINE:
                            original = one(low, **condition, variant="robust", height_um=1600-gap,
                                           gap_um=gap, method="gap_from_MAC" if gap else "MAC")
                        else:
                            original = None if gap else one(controls, **condition, variant="fab")
                        if m in FINE:
                            u, v = fixed_lid(x, gap), fixed_lid(y, gap)
                            pairs[m, gap] = u, v
                            q = measure(u, v, dev)
                            if original:
                                for name in (*METRICS, "Cxx", "Cxy", "Cyx", "Cyy", "b"):
                                    close(original[name], q[name])
                            q.update(field_sha256=r["field_sha256"], bg_sha256=b["field_sha256"],
                                     residual=r["residual"], bg_residual=b["residual"])
                        else:
                            q = {k: float(original[k]) for k in METRICS}
                        error = q["gain"]-goal
                        if original and "F" in original:
                            close(original["F"], abs(error))
                        close(q["L"], math.hypot(q["E"], q["J"]))
                        out.append(dict(meta, scenario=s, height_um=1600-gap, gap_um=gap,
                                        goal=goal, signed=error, F=abs(error),
                                        source="fields" if m in FINE else "table", **q))
                for gap in GAPS:
                    x0, y0 = pairs[50, gap]
                    x1, y1 = pairs[60, gap]
                    changes.append(dict(device=dev, variant=variant, gap_um=gap,
                                        **drift(x0, x1, y0, y1, core)))
            certs.extend(gap_certificate(dev, m, functions[m]) for m in FINE)
    return out, changes, certs


def ranks(table):
    index = {(r["device"], int(r["mesh"]), int(r["gap_um"]), r["variant"]): r for r in table}
    require(len(index) == len(table) == len(GOALS)*4*len(GAPS)*2, "Incomplete or duplicate pair")
    for d, g in GOALS.items():
        for m in (30, 40, *FINE):
            for gap in GAPS:
                state = dict(device=d, mesh=m, gap_um=gap)
                c, f = (index[d, m, gap, v] for v in ("cad", "fab"))
                u, v = (float(r["gain"]) for r in (c, f))
                df = abs(u-g) - abs(v-g)
                mid = .5*(u+v)-g
                close(df*(abs(u-g)+abs(v-g)), (u-v)*2*mid)
                yield dict(state, separation=u-v, midpoint_error=mid, delta_F=df,
                           delta_L=float(c["L"])-float(f["L"]), tie_bg_relative=mid/g)


def phase_probe(m, phase):
    """Rigid shift in both axes of a periodic square-post stencil, unchanged physical obstacle."""
    if m < 8 or abs(phase) > .5:
        raise ValueError((m, phase))
    from reproduction.em_solver import rect_sdf
    centers = (np.arange(m)+.5+phase)/m-.5
    faces = (np.arange(m+1)+phase)/m-.5
    grids = []
    for x, y in ((centers, centers), (faces, centers), (centers, faces)):
        z = rect_sdf(*np.meshgrid(x, y, indexing="ij"), 0., 0., .56, .56, 0.)
        grids.append(np.where(abs(z) <= 1e-12, 0., z))
    system = mac(grids, 1/m, periodic=True)
    rhs = system.F
    a = system.A + sparse.diags(3*rhs.sum(axis=1), format="csc")
    x = _solve(a, rhs, pin=system.pressure[0, 0])
    k = rhs.T @ x
    residual = np.linalg.norm(a@x-rhs)/np.linalg.norm(rhs)
    n = int((grids[0] <= 0).any(axis=1).sum())
    require(residual < 1e-8 and np.linalg.norm(k-k.T) < 1e-10 and
            0 < np.linalg.eigvalsh(k)[0] and abs(k[0, 0]-k[1, 1]) < 1e-10, k)
    return dict(mesh=m, phase=phase, blocked_p=n, blocked_fraction=n/m,
                ndof=len(rhs)-1, Kxx=k[0, 0], Kxy=k[0, 1], root=detroot(k), residual=residual)


def tables():
    points, changes, certs = panel()
    probes = [phase_probe(m, p) for m in (30, 40, 50, 60)
              for p in (0., .125, .25, .299999, .300001, .375)]
    return dict(panel=points, drift=changes, rank=list(ranks(points)), phase=probes, crossing=certs)


def plot():
    """Render the replay data without touching the solver or the source archive."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name):
        with (OUT / f"reversal_{name}.csv").open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))

    panel, change, phase, rank, proof = map(read, ("panel", "drift", "phase", "rank", "crossing"))
    ink, muted, blue, green, red = "#162e3e", "#536878", "#355eaf", "#077866", "#ab3959"
    style = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
             "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.labelcolor": ink,
             "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#aec5cf",
             "xtick.color": muted, "ytick.color": muted, "legend.frameon": False, "legend.fontsize": 9}
    with plt.rc_context(style):
        fig, axs = plt.subplots(2, 2, figsize=(13, 8.25))
        fig.subplots_adjust(left=.09, bottom=.135, right=.966, top=.828, hspace=.57, wspace=.29)
        fig.text(.036, .94, "Why the nominal error ranking changes at M60", fontsize=17, weight="bold")
        fig.text(.036, .90, "2.5D model   /   Locked 40 mm arrays, 1.60 mm plate spacing   /   Circular and complex concentrators",
                 fontsize=11, color=muted)
        a, b, c, d = axs.ravel()
        for ax in axs.ravel():
            ax.grid(axis="y", color="#e0ebee")
            ax.set_axisbelow(True)
            ax.axhline(0., lw=1, color=muted)
        a.set_title("a   Both layouts shift toward higher gain", pad=11)
        a.set_ylabel("Signed gain error  × 1,000")
        meshes = (30, 40, 50, 60)
        legends = list(zip(GOALS, ("Circular", "Complex"), (blue, green)))
        for dev, label, color in legends:
            for v, title, marker, line in (("cad", "CAD", "o", "-"), ("fab", "fab", "s", "--")):
                y = [float(one(panel, device=dev, mesh=m, variant=v, gap_um=0)["signed"]) for m in meshes]
                a.plot(meshes, 1e3*np.array(y), line, color=color, marker=marker, ms=6, lw=2,
                       markerfacecolor="white" if v == "fab" else color, label=f"{label} {title}")
        a.set_xticks(meshes, [f"M{m}" for m in meshes])
        a.set_ylim(-15, 14)
        a.legend(loc="upper left", ncol=2, columnspacing=1.1)
        b.set_title("b   Background and core contributions oppose", pad=11)
        b.set_ylabel("M50 → M60 gain shift  × 1,000")
        cases = [r for r in change if r["gap_um"] == "0"]
        ticks = np.arange(len(cases))
        for key, label, color in (("core_term", "Core", blue), ("bg_term", "Background", green)):
            b.bar(ticks, [1e3*float(r[key]) for r in cases], width=.53, label=label, color=color)
        b.scatter(ticks, [1e3*float(r["gain_drift"]) for r in cases], marker="D", s=58,
                  color=red, edgecolor="white", label="Net", zorder=4)
        b.set_xticks(ticks, ["Circular\nCAD", "Circular\nfab", "Complex\nCAD", "Complex\nfab"])
        b.set_ylim(-32, 43)
        b.legend(ncol=3, loc="upper center")
        c.set_title("c   Periodic square post, fixed physical width", pad=11)
        c.set_ylabel("Mobility  $K_{xx}$  × 1,000")
        c.set_xlabel("Sampling shift along both axes  /  grid spacing")
        for mesh, color, marker in ((50, blue, "o"), (60, green, "s")):
            r = [q for q in phase if int(q["mesh"]) == mesh]
            px, py = np.array([[float(q[k]) for q in r] for k in ("phase", "Kxx")])
            c.plot(px, 1e3*py, marker, ms=6, color=color, label=f"M{mesh}")
        c.axvline(.3, ymax=.8, ls=":", color=red, lw=1.35, zorder=.5)
        c.annotate("34 → 33 blocked rows", (.30, 8.16), (.10, 8.08), fontsize=9,
                   color=red, arrowprops=dict(arrowstyle="->", color=red))
        c.set_xticks((0., .125, .25, .3, .375))
        c.set_ylim(8.055, 8.32)
        c.legend(loc="upper right", ncol=2)
        d.set_title("d   Fixed lid, progressively shorter posts", pad=11)
        d.set_ylabel("M60 absolute error difference  × 1,000")
        d.set_xlabel("Gap from post shortening (μm)")
        for i, (dev, label, color) in enumerate(legends):
            r = one(proof, device=dev, mesh=60)
            cross = (int(r["root_lo_nm"])+int(r["root_hi_nm"]))/2000
            y = [float(one(rank, device=dev, mesh=60, gap_um=g)["delta_F"]) for g in GAPS]
            d.plot(GAPS, 1e3*np.array(y), "o" if not i else "s", color=color, ms=5 if i else 8, label=label)
            d.plot(cross, 0, marker="x", color=color, ms=9, mew=2)
            d.annotate(f"{cross:.2f} μm", (cross, 0), (cross+16, 2.5-4.7*i), fontsize=9, color=color,
                       arrowprops=dict(arrowstyle="->", color=color))
        d.set_xticks(GAPS)
        d.set_ylim(-14, 5)
        d.legend(loc="lower left")
        fig.text(.036, .026, "In d, positive values favor fab. Crosses mark equality within the fixed-lid model. Panel c is a single-cell probe.",
                 fontsize=10, color=muted)
        fig.savefig(OUT / "reversal.png", dpi=160, facecolor="white")
        plt.close(fig)


def run(write=False):
    if write:
        OUT.mkdir(exist_ok=True)
    for name, rows in tables().items():
        path = OUT / f"reversal_{name}.csv"
        fields = list(dict.fromkeys(k for r in rows for k in r))
        if write:
            with path.open("w", newline="", encoding="utf8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            with path.open(encoding="utf8") as stream:
                saved = list(csv.DictReader(stream))
            for got, old in zip(rows, saved, strict=True):
                require(list(old) == fields, path)
                for k in fields:
                    val = got.get(k, "")
                    if isinstance(val, (float, np.floating)):
                        close(val, old[k])
                    else:
                        require(str(val) == old[k], (path, k, val, old[k]))
        print(name, len(rows), "written" if write else "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--plot", action="store_true")
    options = parser.parse_args()
    run(options.write)
    if options.plot:
        plot()
