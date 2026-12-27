"""Signed-angle drift and feasibility diagnostics using only the frozen Stop evidence.

--collect output archives the nominal coarse core samples from existing caches.
--write regenerates summaries and --plot renders a diagnostic figure.
With no options, replay without external caches.
"""
import argparse
import math
from itertools import combinations
from pathlib import Path
import numpy as np
from reproduction import geometry
from . import coop_model
from .balance_model import historic, history as fab_history, field as fab_field
from .reserve_fields import background
from .stop_model import (DATA, ALL, LEVELS, MESHES, rows, frozen, field, geometry_id,
                         load, read, scale, EPS, criterion, report, write_table)

D = "comp_rot"
GRIDS = (*MESHES, 50, 60)
FAB = "fab"
BG = "background"
VARIANTS = (*ALL, FAB)
TARGET = np.pi / 8
DEG = 180. / np.pi
WITNESS = DATA / "restore_angle_core.npz"
COLUMNS = ("Cxx", "Cxy", "Cyx", "Cyy")


def regions():
    x, y = geometry.unit_centroids_mm()
    mask = geometry.device_region_masks(x, y, D)[0]
    radius = geometry.get_device_boundaries(D)[0](np.arctan2(y, x))
    depth = (radius - np.hypot(x, y))[mask] / (x[1, 0] - x[0, 0])
    return mask, np.digitize(depth, [1., 3.])


def collect(root):
    core, _ = regions()
    layouts = {**frozen(), **load(DATA / "stop_shortlist.npz"), (D, FAB): historic()[D, FAB]}
    archive = {}
    for m in MESHES:
        archive[f"{BG}_{m}"] = background(root, D, m, "nominal")[core]
        for v in VARIANTS:
            pair = layouts[D, v]
            if v == FAB:
                a = fab_field(root / "Balance1", D, v, pair, m, "nominal")["fields"]
            else:
                a = field(root / "Stop1", D, v, pair, m, "nominal")
            archive[f"{v}_{m}"] = a[core]
            archive[f"{v}_{m}_key"] = np.array(geometry_id(*pair))
    return archive


def matrix(row):
    return np.array([float(row[j]) for j in COLUMNS]).reshape(2, 2)


def polar(c):
    return .5 * (c[..., 0, 0] + c[..., 1, 1] + 1j * (c[..., 1, 0] - c[..., 0, 1]))


def signed(z):
    return np.angle(z * np.exp(-1j * TARGET), deg=True)


def observations():
    coarse = rows("training") + fab_history(D, FAB)
    fine = rows("extra_points")
    keys = {(r.get("variant", r.get("tag")), int(r["mesh"])): r
            for r in coarse + fine if r["device"] == D and r["scenario"] == "nominal"}
    if len(keys) != len(VARIANTS)*len(GRIDS):
        raise ValueError("Incomplete nominal matrix evidence")
    return keys


def cores(bank):
    """Cellwise matrices, normalized once per grid by its matching background."""
    mask, _ = regions()
    evidence = observations()
    values = {}
    with np.load(DATA / "stop_extra_fields.npz", allow_pickle=False) as finer:
        for m in GRIDS:
            def sample(v):
                if m in MESHES:
                    return bank[f"{v}_{m}"]
                return finer[f"{D}__nominal__{v}__{m}"][mask]
            ref = sample(BG).mean(axis=0)
            for v in VARIANTS:
                x = sample(v)
                r = evidence[v, m]
                if (r["key"] != evidence[v, 30]["key"] or
                        (m in MESHES and r["key"] != bank[f"{v}_{m}_key"].item())):
                    raise ValueError("Mismatched layout")
                if x.shape != (int(mask.sum()), 2, 2) or not np.isfinite(x).all():
                    raise ArithmeticError("Invalid cell responses")
                c = x @ np.linalg.inv(ref)
                if np.max(abs(c.mean(axis=0)-matrix(r))) > 1.e-11:
                    raise AssertionError("Core reconstruction failed")
                values[v, m] = polar(c) / len(c)
    return values


def kernel(z, w):
    """Integral of the reciprocal along a segment in the right half-plane."""
    if min(z.real, w.real) <= 0.:
        raise ValueError("Uncontrolled phase branch")
    return np.log1p((w-z)/z)/(w-z) if w != z else 1./z


def drift(core):
    _, band = regions()
    for v in ALL:
        for m, n in combinations(GRIDS, 2):
            x, y = core[v, m], core[v, n]
            b, c = core[FAB, m], core[FAB, n]
            z0, z1, u0, u1 = [a.sum() for a in (x, y, b, c)]
            k, h = kernel(z0, z1), kernel(u0, u1)
            e0, e1, a0, a1 = map(signed, (z0, z1, u0, u1))
            observed = (e1-a1) - (e0-a0)
            # Keep the common fab drift separate from the layout differential.
            da = DEG*((k-h)*(c-b)).imag
            dp = (y-c)-(x-b)
            inc = DEG*(k*dp).imag
            pieces = np.array([inc[band == j].sum() for j in range(3)])
            trace = DEG*k.imag*dp.real.sum()
            skew = DEG*k.real*dp.imag.sum()
            if max(abs(observed-da.sum()-inc.sum()), abs(sum(pieces)-trace-skew)) > 1.e-10:
                raise ArithmeticError("Inconsistent drift allocation")
            d, f = (z1-z0)/z0, (u1-u0)/u0
            if max(abs(d), abs(f)) >= 1.:
                raise ValueError("Logarithm bound out of range")
            lin = DEG*(d-f).imag
            bound = DEG*sum(abs(r)**2/(2.*(1.-abs(r))) for r in (d, f))
            yield dict(variant=v, first=m, last=n, signed_first=e0, signed_last=e1,
                       fab_first=a0, fab_last=a1, absolute_drift=e1-e0, fab_drift=a1-a0,
                       relative_drift=observed, common=da.sum(), differential=inc.sum(),
                       near=pieces[0], middle=pieces[1], deep=pieces[2],
                       trace=trace, skew=skew, cell_l1=abs(inc).sum(),
                       linear=lin, remainder=abs(observed-lin), bound=bound)


def transfer(core):
    """Leave one layout out in every high-mesh drift estimate."""
    e = {(v, m): signed(a.sum()) for (v, m), a in core.items()}
    for v in ALL:
        for n in (50, 60):
            actual, cap = e[v, n], abs(e[FAB, n])
            offset = [e[w, n]-e[w, 40] for w in ALL if w != v]
            delta = e[v, 40] - e[FAB, 40]
            predictions = {
                "last_signed": e[v, 40],
                "fab": e[FAB, n] + delta,
                "fab_linear": e[FAB, n] + delta + (delta - (e[v, 30]-e[FAB, 30])) *
                              (1./n-1./40)/(1./40-1./30),
                "leave_one": e[v, 40] + np.mean(offset),
                "leave_mid": e[v, 40] + (min(offset)+max(offset))*.5,
            }
            for mode, y in predictions.items():
                yield dict(variant=v, mesh=n, method=mode, prediction=y, actual=actual,
                           cap=cap, error=y-actual, abs_error=abs(y-actual),
                           predicted_ok=int(abs(y)<=cap), actual_ok=int(abs(actual)<=cap))


def reduced():
    direct = {(r["tag"], int(r["mesh"]), r["scenario"]): signed(polar(matrix(r)))
              for r in rows("training") if r["device"] == D}
    with np.load(DATA/"stop_observations.npz", allow_pickle=False) as table:
        target = table[f"{D}__goal"]
        for q in rows("search"):
            if q["device"] != D or not q["slot"]:
                continue
            v, anchor = q["slot"], q["anchor"]
            for method in ("tangent", "z"):
                z = table[f'{D}__{q["variant"]}__{method}']
                for i, (m, s) in enumerate(LEVELS["train"]):
                    base = direct[anchor, m, s]
                    observed = direct[v, m, s]
                    estimate = signed(polar(target + z[i, 3:].reshape(2, 2)))
                    yield dict(variant=v, anchor=anchor, mesh=m, scenario=s, method=method,
                               cells=q["radius"], original=base, estimate=estimate, actual=observed,
                               step=observed-base, error=estimate-observed)

def panel():
    data = {(q["variant"], int(q["mesh"]), q["scenario"]): q
            for q in rows("panel") + rows("census")
            if q["device"] == D and q.get("method", "direct") == "direct"}
    if len(data) != len(ALL)*len(LEVELS["panel"]):
        raise ValueError("Direct control panel incomplete")
    return data


def phase_limit(c, exterior, bound):
    """Largest |angle error| for fixed singular amplitudes and exterior loss."""
    amp = abs(polar(c))
    anti = .5*np.hypot(c[0, 0]-c[1, 1], c[0, 1]+c[1, 0])
    if amp <= anti or bound < np.hypot(exterior, abs(amp-1.)+anti):
        raise ArithmeticError("No phase can recover this cap")
    q = ((np.sqrt(bound**2-exterior**2)-anti)**2-(amp-1.)**2)/(4.*amp)
    return 2.*DEG*np.arcsin(np.sqrt(min(1., max(0., q))))


def limits(data):
    """Solve the inverse images of all inherited low-mesh gates and two fine angles."""
    core = observations()
    _, _, caps, n, short, _ = coop_model.constants(D)
    controls = {}
    for k in ("L", "F"):
        for level, indices in LEVELS.items():
            controls[k, level] = max(float(data["inc", m, s][k]) for m, s in indices)
    for v in ALL:
        for m, s in LEVELS["panel"]:
            r, h = data[v, m, s], data["inc", m, s]
            c = matrix(r)
            angle = signed(polar(c))
            f = np.sin(float(h["F"])/(2.*DEG)) + EPS/(2.*scale(s))
            fcaps = {"DF": 2.*DEG*np.arcsin(min(1., f))}
            lcaps = {"DL": float(h["L"])+EPS/scale(s)}
            for level, indices in LEVELS.items():
                if (m, s) in indices:
                    fcaps["K_" + level] = controls["F", level]
                    lcaps["W_" + level] = controls["L", level]
            j = MESHES.index(m)
            states = [name for g, name in LEVELS["train"][:12] if g == m]
            if s == "nominal":
                fcaps["nominal_fab"] = caps[2+j]
                lcaps["nominal_fab"] = caps[j]
                lcaps["nominal_fixed"] = n
                lcaps["nominal_H"] = max(float(data["inc", g, s]["L"]) for g in MESHES)
                if float(r["b"]) > caps[8+j]:
                    raise ArithmeticError("Invariant anti-linear constraint failed")
            if s == "short160":
                fcaps["short"] = short[j]
            if s in states[:5]:
                fcaps["fab5"] = caps[4+j]
            if s in states:
                fcaps["fab6"] = caps[10+j]
            if s == "plus5":
                lcaps["plus5"] = caps[6+j]
            fkey, lkey = min(fcaps, key=fcaps.get), min(lcaps, key=lcaps.get)
            fmax = fcaps[fkey]
            lmax = phase_limit(c, float(r["E"]), lcaps[lkey])
            cap = min(lmax, fmax)
            yield dict(variant=v, mesh=m, scenario=s, angle=angle, fcap=fmax,
                       lcap=lmax, max_L=lcaps[lkey], limit=cap, reason=fkey if fmax<=lmax else lkey,
                       lo=-cap-angle, hi=cap-angle)
        for m in (50, 60):
            e = signed(polar(matrix(core[v, m])))
            cap = abs(signed(polar(matrix(core[FAB, m]))))
            yield dict(variant=v, mesh=m, scenario="nominal", angle=e, fcap=cap,
                       lcap="", max_L="", limit=cap, reason="nominal_fab", lo=-cap-e, hi=cap-e)


def fit(intervals, t):
    """Maximize the uniform phase reserve under u[m] = a + b*t[m]."""
    groups = sorted(set(t.values()))
    pairs = []
    for g in groups:
        lo = max(r["lo"] for r in intervals if t[r["mesh"]] == g)
        for h in groups:
            hi = min(r["hi"] for r in intervals if t[r["mesh"]] == h)
            pairs.append(((hi-lo)/2., (g-h)/2.))
    # Lower envelope of lines. Every nonflat optimum occurs at a breakpoint.
    bset = [0.]
    for (c, f), (d, g) in combinations(pairs, 2):
        if f != g:
            bset.append((d-c)/(f-g))
    reserve = max(min(c+b*f for c, f in pairs) for b in bset)
    if len(groups) > 1:
        left = max((reserve-c)/f for c, f in pairs if f>0.)
        right = min((reserve-c)/f for c, f in pairs if f<0.)
        if left > right + 1.e-10:
            raise AssertionError("Inconsistent slope interval")
        slope = min(max(0., left), right)
    else:
        slope = 0.
    al = max(r["lo"]+reserve-slope*t[r["mesh"]] for r in intervals)
    ah = min(r["hi"]-reserve-slope*t[r["mesh"]] for r in intervals)
    intercept = min(max(0., al), ah)
    shift = {m: intercept + slope*t[m] for m in GRIDS}
    check = min(r["limit"]-abs(r["angle"]+shift[r["mesh"]]) for r in intervals)
    if abs(check-reserve) > 1.e-10:
        raise AssertionError("Incorrect minimax reserve")
    return reserve, intercept, slope, shift


def rotate(c, angle_deg):
    x = angle_deg/DEG
    return np.array([[np.cos(x), -np.sin(x)], [np.sin(x), np.cos(x)]]) @ c


def recheck(data, v, shift):
    """Apply each response-space witness to matrices and run the original gates."""
    metrics = {}
    for m, s in LEVELS["panel"]:
        r = data[v, m, s]
        c = rotate(matrix(r), shift[m])
        j = np.linalg.norm(c-rotate(np.eye(2), TARGET*DEG), 2)
        b = .5*np.hypot(c[0, 0]-c[1, 1], c[0, 1]+c[1, 0])
        metrics[m, s] = (np.hypot(float(r["E"]), j), abs(signed(polar(c))), b)
    hard = 0.
    for level in ("train", "direct", "panel"):
        seq = LEVELS[level]
        l, f, b = np.array([metrics[k] for k in seq]).T
        ctl = [np.array([float(data["inc", m, s][j]) for m, s in seq]) for j in ("L", "F")]
        z = report(criterion(D, l, f, b, inherited=hard,
                             reference=(*ctl, np.array([scale(s) for m, s in seq]))))
        hard = z["hard"]
    ctrl = observations()
    fine = max(abs(signed(polar(rotate(matrix(ctrl[v, m]), shift[m])))) /
               abs(signed(polar(matrix(ctrl[FAB, m])))) for m in (50, 60))
    return dict(hard=hard, DL=z["DL"], DF=z["DF"], fine_angle_ratio=fine,
                passed=int(z["feasible"] and fine<=1.+1.e-10))


def windows(intervals):
    for v in ALL:
        subset = [q for q in intervals if q["variant"]==v]
        nom = [q for q in subset if q["scenario"]=="nominal"]
        # H touches more than one inherited limit. Break numerical ties by row order.
        left = max(subset, key=lambda r:round(r["lo"], 12))
        right = min(subset, key=lambda r:r["hi"])
        lo, hi = max(q["lo"] for q in nom), min(q["hi"] for q in nom)
        local = {k+str(m): f(q[k] for q in subset if q["mesh"]==m)
                 for k, f in [("lo",max),("hi",min)] for m in GRIDS}
        yield dict(variant=v, nominal_lo=lo, nominal_hi=hi, nominal_center=(hi+lo)/2,
                   lower=left["lo"], lower_mesh=left["mesh"], lower_case=left["scenario"],
                   lower_source=left["reason"], upper=right["hi"], upper_mesh=right["mesh"],
                   upper_case=right["scenario"], upper_source=right["reason"],
                   gap=left["lo"]-right["hi"], **local)


def correction(data, intervals):
    models = dict(common=lambda m:0., affine=lambda m:40./m-1.,
                  split=lambda m:float(m>=50))
    for v in ALL:
        part = [r for r in intervals if r["variant"] == v]
        for name, func in models.items():
            reserve, a, b, shift = fit(part, {m:func(m) for m in GRIDS})
            check = recheck(data, v, shift)
            if int(reserve>=-1.e-10) != check["passed"]:
                raise ArithmeticError("Phase interval and matrix gate disagree")
            yield dict(variant=v, model=name, reserve=reserve, intercept=a, slope=b,
                       **{"u"+str(m):s for m,s in shift.items()}, **check)


def overlap():
    pool = {**frozen(), **load(DATA/"stop_shortlist.npz"), (D, FAB):historic()[D, FAB]}
    s0, p0 = pool[D, FAB]
    x, y = geometry.unit_centroids_mm()
    r1, r2, *_ = geometry.get_device_boundaries(D)
    arg = np.arctan2(y, x)
    rad = np.hypot(x, y)
    pitch = x[1, 0]-x[0, 0]
    changed = {}
    identical = np.ones(s0.shape, dtype=bool)
    ids = observations()
    for v in VARIANTS:
        s, p = pool[D, v]
        if geometry_id(s, p) != ids[v, 30]["key"]:
            raise ArithmeticError("Layout mismatch")
        if v == FAB:
            continue
        changed[v] = (s0!=s) | (p0!=p).any(axis=-1)
        a, b = pool[D, "inc"]
        identical &= (s==a) & (p==b).all(axis=-1)
    union = np.logical_or.reduce(list(changed.values()))
    common = np.logical_and.reduce(list(changed.values()))
    if np.any(~geometry.device_region_masks(x, y, D)[1] & union):
        raise ArithmeticError("Changes outside the shell")
    for name, mask in {**changed, "union":union, "common":common,
                       "same_tile":common & identical}.items():
        yield dict(variant=name, count=int(mask.sum()),
                   inner=int(np.count_nonzero(mask & (rad-r1(arg)<pitch))),
                   outer=int(np.count_nonzero(mask & (r2(arg)-rad<pitch))))


def separation(intervals):
    """A necessary change even when all other hydraulic quantities are allowed to vary."""
    subset = {(q["variant"],q["mesh"],q["scenario"]):q for q in intervals}
    for q in rows("search"):
        if q["device"]!=D or not q["slot"]:
            continue
        v, w = q["anchor"], q["slot"]
        short = subset[v,40,"short160"]
        nominal = subset[v,50,"nominal"]
        delta_s = subset[w,40,"short160"]["angle"]-short["angle"]
        delta_n = subset[w,50,"nominal"]["angle"]-nominal["angle"]
        gap = (-short["fcap"]-short["angle"])-(nominal["fcap"]-nominal["angle"])
        yield dict(anchor=v, variant=w, cells=q["radius"], short_step=delta_s,
                   nominal_step=delta_n, attained=delta_s-delta_n, necessary=gap,
                   deficit=gap-delta_s+delta_n)


ALPHA = .001  # (160 / 1600)^3
DRAG = 3.     # 12 / (1600 / 800)^2


def closed(a, k):
    """Depth-averaged rather than integrated response. Common depth cancels."""
    i = np.eye(2)
    return ((1.-ALPHA)*a+ALPHA*(i/DRAG-k)) @ np.linalg.inv(i-ALPHA*DRAG*k)


def fine_stats():
    core = regions()[0]
    with np.load(DATA/"stop_extra_fields.npz", allow_pickle=False) as src:
        for m in (50, 60):
            def sample(v):
                a = src[f"{D}__nominal__{v}__{m}"]
                return a[core].mean(axis=0), a.mean(axis=(0, 1))
            a0, k0 = sample(BG)
            b = closed(a0, k0)
            measurements = {v:sample(v) for v in VARIANTS}
            for v, (a,k) in measurements.items():
                if (np.linalg.norm(k-k.T)>1.e-10 or np.linalg.eigvalsh(k)[0]<=0.
                        or DRAG*np.linalg.norm(k,2)>1.):
                    raise ArithmeticError("Nonpassive mean")
                yield m, v, a0, b, a, k, max(np.linalg.norm(k-j,2) for _,j in measurements.values())


def closure_audit():
    """Compare a strict short-height counterfactual with the physical allowance."""
    raw = {(int(q["mesh"]), q["variant"], q["scenario"]):q for q in rows("extra_points")
           if q["device"]==D}
    bank = {(m,v):(bg,b,a,k,d) for m,v,bg,b,a,k,d in fine_stats()}
    i = np.eye(2)
    for (m,v),(bg,b,a,k,diameter) in bank.items():
        if v == FAB:
            continue
        z = polar(a@np.linalg.inv(bg))
        p = np.linalg.inv(i-ALPHA*DRAG*k) @ np.linalg.inv(b)
        g = (1.-ALPHA)*bg @ p
        d = ALPHA*(i/DRAG-k) @ p
        eta = polar(d)
        zeta = polar((1.-ALPHA)*a @ p)
        q = signed(zeta+eta)
        ref = raw[m,"inc","short160"]
        if (abs(signed(z)-float(raw[m,v,"nominal"]["angle_deg"])+22.5)>1.e-10 or
                abs(q-float(raw[m,v,"short160"]["angle_deg"])+22.5)>1.e-10):
            raise ArithmeticError("Mismatched height closure")
        fab_a, fab_k = bank[m,FAB][2:4]
        fab_short = abs(signed(polar(closed(fab_a, fab_k) @ np.linalg.inv(b))))
        c0 = float(raw[m,FAB,"nominal"]["F"])
        ch = float(ref["F"])
        pair = 2.*DEG*np.arcsin(np.sin(ch/(2.*DEG))+EPS/(2.*scale("short160")))
        csoft = min(fab_short, pair)
        ell = float(raw[m,"inc","nominal"]["L"])+EPS/scale("nominal")
        zg = polar(g)
        anti = .5*np.hypot(g[0,0]-g[1,1], g[0,1]+g[1,0])
        norm = np.linalg.norm
        lip = ALPHA*(1.+DRAG*(1.+ell)*norm(bg,2))*norm(np.linalg.inv(b),2)/(1.-ALPHA)
        if abs(eta)>=abs(zeta):
            raise ArithmeticError("Angle roots are not monotone")

        def root(angle):
            theta = TARGET + angle/DEG
            u = theta-np.angle(zeta)+np.arcsin(-(np.exp(-1j*theta)*eta).imag/abs(zeta))
            if abs(signed(zeta*np.exp(1j*u)+eta)-angle)>1.e-10:
                raise ArithmeticError("Wrong inverse branch")
            return u*DEG

        for name, cap in (("strict_H",ch), ("fab_and_pair",csoft)):
            if abs(np.angle(zg))+(c0+cap)/DEG >= np.pi/2:
                raise ArithmeticError("Need a nonmonotone angle bound")
            fmax = (np.exp(1j*(c0+cap)/DEG)*zg).imag
            bias = (np.exp(-1j*(TARGET-cap/DEG))*eta).imag
            if not fmax > 0:
                raise ArithmeticError("Need a different amplitude bound")
            bound = (1.+ell)*fmax + ell*max(0., anti-fmax) + bias
            lo = max(-c0-signed(z),root(-cap))
            hi = min(c0-signed(z),root(cap))
            yield dict(variant=v, mesh=m, condition=name, nominal=signed(z), short=q,
                       max_nominal=c0, fab_short=fab_short, H_short=ch, max_short=cap,
                       rho=abs(eta/zeta), lo=lo, hi=hi, phase_possible=int(lo<=hi),
                       max_L=ell, gain_factor=fmax, shear_factor=anti, bias=bias, bound=bound,
                       lip=lip, excluded_radius=max(0.,-bound/lip), max_distance=diameter)


def results(bank):
    core = cores(bank)
    data = panel()
    intervals = list(limits(data))
    return dict(overlap=list(overlap()), drift=list(drift(core)), transfer=list(transfer(core)),
                separation=list(separation(intervals)), closure=list(closure_audit()),
                reduced=list(reduced()), limits=intervals, windows=list(windows(intervals)),
                correction=list(correction(data, intervals)))


def verify(tables):
    for k, values in tables.items():
        table = read(DATA/f"restore_angle_{k}.csv")
        for a,b in zip(values, table, strict=True):
            if set(a) != set(b):
                raise ValueError("Audit columns changed")
            for name,v in a.items():
                if isinstance(v,str):
                    ok = v == b[name]
                else:
                    ok = math.isclose(v, float(b[name]), abs_tol=1.e-9, rel_tol=1.e-10)
                if not ok:
                    raise ValueError((k, name, v, b[name]))


def plot(tables, destination):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.lines import Line2D

    # Millidegrees keep all four axes readable at the scale of the thresholds.
    ink, blue, coral, mint, grey = "#132c43", "#165790", "#b1422b", "#147368", "#8895a4"
    face = "#f0f4f8"
    style = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
             "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
             "axes.spines.right": False, "axes.spines.top": False,
             "axes.spines.left": False, "axes.spines.bottom": False,
             "axes.axisbelow": True, "axes.titlepad": 12,
             "xtick.major.size": 0, "ytick.major.size": 0}
    with mpl.rc_context(style):
        fig, axs = plt.subplots(2, 2, figsize=(11, 7.45))
        a, b, c, d = axs.ravel()
        for ax, key, title in zip(axs.ravel(), "ABCD",
                                  ("Signed error from 22.5°", "Layout minus fab",
                                   "Mean relative drift", "G: allowed phase shift"), strict=True):
            ax.set_title(f"{key}    {title}", loc="left", fontweight=650)
            ax.grid(axis="y" if ax is not d else "x", color="#d9e1ea", linewidth=.7)
        obs = observations()
        e = {v: 1000.*np.array([signed(polar(matrix(obs[v, m]))) for m in GRIDS])
             for v in VARIANTS}
        for ax in (a, b):
            ax.set_xticks(GRIDS, [f"M{m}" for m in GRIDS])
            ax.axhline(0., color=ink, lw=.8)
            ax.set_ylabel("millidegrees")
            ax.set_xlim(27.5, 62.5)
        for v in ALL:
            color, alpha = (blue, 1.) if v == "guard" else (grey, .6)
            for ax, val in ((a, e[v]), (b, e[v]-e[FAB])):
                ax.plot(GRIDS, val, "o-", lw=2.3 if v == "guard" else 1.1,
                        ms=5 if v == "guard" else 3, color=color, alpha=alpha,
                        zorder=5 if v == "guard" else 2)
        a.plot(GRIDS, e[FAB], "s--", color=coral, lw=1.8, ms=5, zorder=6)
        a.legend(handles=[Line2D([], [], color=coral, linestyle="--", marker="s", label="fab"),
                          Line2D([], [], color=blue, marker="o", label="G"),
                          Line2D([], [], color=grey, marker="o", label="other layouts")],
                 ncol=1, loc="upper left", frameon=False, borderaxespad=.2)
        a.set_ylim(-55, 165)
        b.set_ylim(-5, 25)
        b.fill_between([27.5, 32.5], 0., 25., color="#e3f3ee", zorder=0)
        b.fill_between([37.5, 62.5], -5., 0., color="#e3f3ee", zorder=0)
        b.text(60., -3.1, "feasible side", ha="right", va="center", color=mint)
        b.annotate("7 of 7 fail", xy=(50, 9.4), xytext=(51.8, 16.5), color=coral,
                   arrowprops={"arrowstyle": "->", "color": coral, "lw": 1.})
        c.set_ylabel("millidegrees")
        c.axhline(0., color=ink, lw=.8)
        x = np.arange(3)
        c.set_xticks(x, ["30 → 40", "40 → 50", "50 → 60"])
        c.set_ylim(-14, 11)
        for j, key, label, colour in ((-1, "common", "Reference", grey),
                                      (0, "trace", "Trace", mint),
                                      (1, "skew", "Skew", blue)):
            y = [1000.*np.mean([r[key] for r in tables["drift"] if
                                 r["first"] == m and r["last"] == m+10])
                 for m in GRIDS[:-1]]
            c.bar(x+j*.24, y, width=.21, color=colour, label=label)
        c.legend(frameon=False, loc="upper left", ncol=3, handlelength=1.,
                 columnspacing=1., borderaxespad=.25)
        window, = [r for r in tables["windows"] if r["variant"] == "guard"]
        row, = [r for r in tables["correction"] if r["variant"] == "guard"
                and r["model"] == "split"]
        d.axvline(0., color=grey, lw=.8)
        d.set_xlim(-13., 4.)
        d.set_ylim(-.8, 3.85)
        d.set_yticks([3, 2, 1, 0], ["M30", "M40", "M50", "M60"])
        d.set_xticks([-12, -9, -6, -3, 0, 3])
        d.xaxis.set_major_formatter(FuncFormatter(lambda x, pos:f"{x:+g}" if x else "0"))
        start, stop = 1000.*window["hi50"], 1000.*window["lo40"]
        d.axvspan(start, stop, color="#f9e7df")
        for y, m in zip([3, 2, 1, 0], GRIDS, strict=True):
            lo, hi = 1000.*window[f"lo{m}"], 1000.*window[f"hi{m}"]
            d.plot([max(-12.5, lo), hi], [y, y], color=mint, lw=4, solid_capstyle="round")
            if lo < -13.:
                d.plot(-12.5, y, "<", ms=9, color=mint)
            d.plot(1000.*row[f"u{m}"], y, "o", ms=8, color=blue, markeredgecolor="white")
        d.annotate("", xy=(start, 1.5), xytext=(stop, 1.5),
                   arrowprops={"arrowstyle": "<->", "color": coral})
        d.text(.5*(start+stop), 1.7, f"{stop-start:.3f}", ha="center", color=coral, fontsize=9)
        d.set_xlabel("millidegrees")
        fig.subplots_adjust(hspace=.52, wspace=.26, left=.084, right=.965, top=.94, bottom=.14)
        fig.text(.084, .038, "Previous candidate pool   /   A–C  Nominal response    "
                 "D  All low-grid gates and fine-grid nominal angles. Dots show the split fit.",
                 fontsize=9, bbox={"facecolor": face, "edgecolor": "none", "pad": 6})
        destination.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(destination, dpi=155)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Read existing raw caches under this directory")
    parser.add_argument("--write", action="store_true", help="Publish summaries")
    parser.add_argument("--plot", action="store_true", help="Render the diagnostic figure")
    args = parser.parse_args()
    if args.collect is not None:
        samples = collect(args.collect.resolve())
    else:
        with np.load(WITNESS, allow_pickle=False) as f:
            samples = dict(f)
    tables = results(samples)
    if args.write:
        if args.collect is not None:
            np.savez_compressed(WITNESS, **samples)
        for label, records in tables.items():
            write_table(DATA/f"restore_angle_{label}.csv", records)
    else:
        verify(tables)
    if args.plot:
        plot(tables, DATA.parent / "figures" / "restore_angle.png")
    print({label:len(records) for label,records in tables.items()})
