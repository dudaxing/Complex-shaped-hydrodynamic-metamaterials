"""Full-factorial cross-process diagnosis for archived complex concentrator layouts.

Collecting needs local MAC snapshots plus the independent bridge_gain_fields run.
The released response archive suffices for the numerical analysis and tests.
"""
import argparse
import csv
import hashlib
from itertools import permutations
from pathlib import Path

import numpy as np
from .bridge_gain_fields import (ROOT, DEV, CORE, SHELL, NAMES, MESHES, DATA, maps, process,
                                 signature, filename, geometry_id, geometry)
from .tol_response import write_table
from . import bridge_gain_regions as regional
from .bridge_gain_corner import sweep

MEASURED = {0: "nominal", 1: "plus5", 15: "mix_plus_1640_0"}
OTHER = ("short160", "plus5_short160", "mix_plus_1560_80", "plus2_shell")
FACTORS = ("offset", "shrink", "opening", "depth")
ARCHIVE = "bridge_gain_response.npz"


def read(name):
    with (DATA/("coop_"+name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def observations():
    out = {}
    pairs = maps()[0]
    for family in ("direct", "plus", "shell"):
        for row in read(family):
            if row["device"] != DEV or row.get("arm", "fixed") != "fixed":
                continue
            case = row.get("variant") or {"full": "full", "refine": "fixed_refine"}.get(row["tag"])
            state = row["scenario"]
            if case not in NAMES[1:] or state not in (*MEASURED.values(), *OTHER):
                continue
            key = int(row["mesh"]), state, case
            if key in out or row["key"] != geometry_id(*pairs[case]):
                raise ValueError("Invalid historical observation")
            out[key] = row
    return out


def direct(source=None):
    source = observations() if source is None else source

    def matrix(row):
        return np.array([float(row["C"+k]) for k in ("xx", "xy", "yx", "yy")]).reshape(2, 2)

    return {(m, s): np.stack([matrix(source[m, s, v]) for v in NAMES[1:]])
            for m in MESHES for s in (*MEASURED.values(), *OTHER)}


def losses():
    from scipy.optimize import brentq
    source = observations()
    goal = np.exp(.5)
    rows = []
    for (m, s), C in direct(source).items():
        def data(key):
            return np.array([float(source[m, s, name][key]) for name in NAMES[1:]])

        def diff(x):
            return x[1]-x[0]

        L, E, g, J = map(data, ("L", "E", "gain", "J"))
        b = abs(v(C))
        u = .5*(C[:, 0, 0]+C[:, 1, 1]+1j*(C[:, 1, 0]-C[:, 0, 1]))
        a, R = abs(u), abs(u-goal)
        c = u.real/a
        for left, right in ((g, np.sqrt(np.linalg.det(C))), (R+b, J), (np.hypot(E, J), L)):
            np.testing.assert_allclose(left, right, atol=2.e-13, rtol=0.)
        outer = E.mean()/L.mean()
        inner = J.mean()/L.mean()
        radial = inner*(a.mean()-goal*c.mean())/(R.mean()*a.mean())
        amounts = (outer*diff(E), radial*g.mean()*diff(g), -inner*goal*a.mean()/R.mean()*diff(c),
                   (inner+radial*b.mean())*diff(b))
        if abs(sum(amounts)-diff(L)) > 1.e-12:
            raise ArithmeticError("Loss components do not close")

        def loss(y):
            return np.hypot(E[1], y+abs(np.hypot(g[1], y)*u[1]/a[1]-goal))

        allowed = brentq(lambda y: loss(y)-L[0], 0., 1., xtol=1.e-15) if loss(0.) <= L[0] else ""
        rows.append(dict(mesh=m, state=s, delta_L=diff(L), delta_E=diff(E), delta_J=diff(J),
                         delta_g=diff(g), delta_b=diff(b), h_L=L[0], x_L=L[1], h_b=b[0], x_b=b[1],
                         ext=amounts[0], gain=amounts[1], orientation=amounts[2], nonconformal=amounts[3],
                         b_limit=allowed, zero_b_margin=L[0]-loss(0.), frozen_b_margin=L[0]-loss(b[0])))
    return rows


def channel(root, pairs, m, s):
    from .coop_model import source
    from .fab_panel import control, BG
    from .fab_mac import location, pending
    fixed = root.parent/"Coop1_fixed"
    if s == MEASURED[15]:
        files = (BG, (DEV, NAMES[1]), (DEV, NAMES[2]))
        folder = root.parent/"Coop1_plus"
        bank = dict(zip(files, pairs.values(), strict=True))
        raw = []
    elif s in MEASURED.values():
        folder = fixed/"trials"
        bank = {(DEV, "refine"): pairs[NAMES[2]]}
        raw = [control(root.parent, m, s), source(fixed, DEV, NAMES[1], pairs[NAMES[1]], m, s)["fields"]]
    else:
        raise ValueError(s)
    if pending(folder, bank, (m,), (s,)):
        raise FileNotFoundError((m, s))
    for name in bank:
        with np.load(location(folder, m, s, name)) as z:
            raw.append(z["fields"])
    return np.stack([u[CORE].mean(axis=0) for u in raw])


def collect(root, dest):
    pairs, keys, _, edits = maps()
    measured = direct()
    shape = len(MESHES), 16
    arrays = dict(layout=np.empty((*shape, 2, len(edits), 2, 2)), cells=edits,
                  controls=np.empty((2, len(regional.PROFILES), 6, 3, 2, 2)),
                  raw=np.empty((*shape, 3, 2, 2)), mac=np.empty((2, 3, 3, 2, 2)),
                  flow_shift=np.empty((2, 3, 2, 2500, 2, 2)),
                  counts=np.empty((*shape, 3, 2500, 3), dtype=np.int16),
                  sealed=np.empty((*shape, 3, 2500), dtype=np.int16),
                  keys=[geometry_id(*v) for v in pairs.values()])
    ledger = []
    for j, m in enumerate(MESHES):
        h = signature(m)
        for k, s in enumerate(MEASURED.values()):
            z = arrays["mac"][j, k] = channel(root, pairs, m, s)
            np.testing.assert_allclose(z[1:]@np.linalg.inv(z[0]), measured[m, s], rtol=0., atol=1.e-11)
        for mask in range(16):
            with np.load(filename(root, m, mask)) as z:
                U = z["fields"]
                checksum = hashlib.sha256(U.tobytes()).hexdigest()
                if (z["key"] != h or m != z["m"] or mask != z["mask"] or checksum != z["checksum"]
                        or not np.array_equal(z["ids"], edits) or not np.isfinite(U).all()
                        or len(keys) != z["blocks"]):
                    raise ValueError("Inconsistent R6 snapshot")
                arrays["raw"][j, mask] = U[:, CORE].mean(axis=1)
                arrays["layout"][j, mask] = z["changes"]
                for name in ("counts", "sealed"):
                    arrays[name][j, mask] = z[name]
                if mask == 15:
                    arrays["flow_shift"][j] = z["process_change"]
                for a, (role, diag) in enumerate(zip(NAMES, z["times"], strict=True)):
                    ledger.append(dict(mesh=m, mask=mask, zone=7, role=role, key=arrays["keys"][a],
                                       factors=1, primal=2, adjoint=2, residual=diag[0], adj_residual=diag[1],
                                       flux=diag[2], symmetry=diag[3], solve_s=diag[4], code=h, fields=checksum,
                                       nblocks=len(keys) if a == 0 else 0,
                                       samples=len(keys) if a == 0 and mask < 8 else 0,
                                       wall_s=z["wall_s"].item() if a == 0 else 0.,
                                       local_s=z["local_s"].item() if a == 0 else 0.))
        with np.load(regional.output(root, m)) as z:
            means = z["means"]
            code = regional.code(m)
            checksum = hashlib.sha256(means.tobytes()).hexdigest()
            if z["mesh"] != m or z["key"] != code or checksum != z["checksum"]:
                raise ValueError("Wrong zone controls")
            arrays["controls"][j] = means
            for k, p in enumerate(regional.PROFILES):
                for i in range(1, 7):
                    for a, role in enumerate(NAMES):
                        diag = z["times"][k, i-1, a]
                        add = ([0, 1] if k == 0 else [2]) if i == 1 and a == 0 else []
                        ledger.append(dict(mesh=m, mask=p, zone=i, role=role, key=arrays["keys"][a],
                                           factors=1, primal=2, adjoint=0, residual=diag[0], adj_residual="",
                                           flux=diag[1], symmetry=diag[2], solve_s=diag[3], code=code, fields=checksum,
                                           nblocks=len(keys)*len(add), samples=len(keys)*len(add),
                                           wall_s=sum(z["walltime"][add]), local_s=sum(z["local"][add])))
    check(arrays)
    np.savez_compressed(dest/ARCHIVE, **arrays)
    write_table(dest/"bridge_gain_cost.csv", ledger)
    write_table(dest/"bridge_gain_corner.csv", sweep())


def check(arrays):
    pairs, _, _, edits = maps()
    if not (np.array_equal(arrays["cells"], edits)
            and np.array_equal(arrays["keys"], [geometry_id(*a) for a in pairs.values()])):
        raise ValueError("Wrong frozen layouts")
    raw = arrays["raw"]
    if any(not np.isfinite(arrays[k]).all() for k in ("raw", "layout", "mac", "flow_shift", "controls")):
        raise ValueError("Nonfinite response")
    layout = arrays["layout"].sum(axis=3)
    shifts = arrays["flow_shift"].sum(axis=3)
    if (np.max(abs(layout-(raw[:, :, 2]-raw[:, :, 1])[:, :, None])) >= 1.e-11
            or np.max(abs(shifts-(raw[:, 15]-raw[:, 1])[:, :, None])) >= 1.e-11):
        raise ValueError("The two endpoint identities did not close")
    np.testing.assert_array_equal(arrays["counts"][:, :8], arrays["counts"][:, 8:])
    np.testing.assert_array_equal(arrays["sealed"][:, :8], arrays["sealed"][:, 8:])


def v(C):
    return .5*(C[..., 0, 0]-C[..., 1, 1]+1j*(C[..., 1, 0]+C[..., 0, 1]))


def prod(x, y):
    return np.real(np.conj(x)*y)


def response(h, q):
    delta = q-h
    p = np.conj(h)*delta/abs(h)
    den = abs(q)+abs(h)+p.real
    if den < 1.e-12 or min(abs(h), abs(delta)) < 1.e-12:
        raise ArithmeticError("Singular diagnostic")
    return dict(h_re=h.real, h_im=h.imag, h_abs=abs(h), h_angle=np.angle(h, deg=True),
                x_re=q.real, x_im=q.imag, x_abs=abs(q), delta_re=delta.real, delta_im=delta.imag,
                delta_norm=abs(delta), delta_angle=np.angle(delta, deg=True),
                projection=p.real, transverse=p.imag, remainder=p.imag**2/den,
                tmax=-2*prod(h, delta)/abs(delta)**2, delta_b=abs(q)-abs(h),
                delta_b2=abs(q)**2-abs(h)**2)


def shapley(values, bits, initial=0):
    terms = np.zeros(len(bits))
    orders = list(permutations(range(len(bits))))
    for order in orders:
        i = initial
        for index in order:
            j = i | bits[index]
            terms[index] += (values[j]-values[i])/len(orders)
            i = j
    return terms


def measured_rows(measured):
    comparison, splits = [], []
    for m in MESHES:
        for state in (*MEASURED.values(), *OTHER):
            comparison.append(dict(mesh=m, state=state, **response(*v(measured[m, state]))))
        p, z = v(measured[m, MEASURED[1]])
        q, w = v(measured[m, MEASURED[15]])
        values = []
        for i in range(8):
            axis = q if i & 2 else p
            h = abs(q if i & 1 else p)*axis/abs(axis)
            delta = w-q if i & 4 else z-p
            values.append(abs(h+delta)-abs(h))
        a, b, c = shapley(values, (1, 2, 4))
        splits.append(dict(mesh=m, size=a, phase=b, increment=c, change=values[-1]-values[0],
                           by_base_sq=prod(q-p, w-q+z-p), by_increment_sq=prod(z+w, (w-q)-(z-p)),
                           **{"case"+str(j): y for j, y in enumerate(values)}))
    return comparison, splits


def factorial(arrays, measured):
    observations, effects, calibration = [], [], []
    for j, m in enumerate(MESHES):
        raw = arrays["raw"][j]
        direct = dict(zip(MEASURED, arrays["mac"][j], strict=True))
        for method, offset in (("raw", 0.), ("nominal", direct[0]-raw[0]), ("plus5", direct[1]-raw[1])):
            terms = []
            for mask in range(16):
                means = raw[mask]+offset
                C = means[1:]@np.linalg.inv(means[0])
                item = response(*v(C))
                terms.append(item)
                bias, shrink, radius, depth = process(mask)
                observations.append(dict(mesh=m, method=method, mask=mask, offset_um=bias,
                                         shrink=shrink, opening_um=radius, depth_um=depth, **item))
            for feature in ("delta_b", "delta_b2", "h_re", "h_im", "delta_re", "delta_im"):
                data = np.array([r[feature] for r in terms])
                for base in (0, 1):
                    bits = (1, 2, 4, 8)[base:]
                    allocation = np.r_[np.zeros(base), shapley(data, bits, base)]
                    effects.append(dict(mesh=m, method=method, base=base, feature=feature,
                                        change=data[15]-data[base], **dict(zip(FACTORS, allocation, strict=True))))
        for mask, s in MEASURED.items():
            mean = raw[mask]
            truth = v(measured[m, s])
            h, q = truth
            for r in [x for x in observations if x["mesh"] == m and x["mask"] == mask]:
                estimates = r["h_re"]+1j*r["h_im"], r["x_re"]+1j*r["x_im"]
                calibration.append(error(m, s, r["method"], h, q, *estimates))
            # Anchor H on the measured state. Only the finite-layout jump comes from R6.
            jump = v((mean[2]-mean[1])@np.linalg.inv(direct[mask][0]))
            calibration.append(error(m, s, "paired", h, q, h, h+jump))
    return observations, effects, calibration


def error(mesh, s, method, h, q, p, z):
    return dict(mesh=mesh, state=s, method=method, error_h=abs(p-h), error_x=abs(z-q),
                error_jump=abs((z-p)-(q-h)), predicted=abs(z)-abs(p), actual=abs(q)-abs(h),
                error=abs(abs(z)-abs(p)-(abs(q)-abs(h))))


def spatial_controls(arrays):
    rows, effects = [], []
    for j, mesh in enumerate(MESHES):
        raw = arrays["raw"][j]
        for k, p in enumerate(regional.PROFILES):
            series = np.concatenate([raw[[1]], arrays["controls"][j, k], raw[[p]]], axis=0)
            corrected = series+(arrays["mac"][j, 1]-raw[1])
            values = []
            for i, means in enumerate(corrected):
                item = response(*v(means[1:]@np.linalg.inv(means[0])))
                rows.append(dict(mesh=mesh, mask=p, zone=i, **item))
                values.append(item)
            for feature in ("delta_b", "delta_b2", "h_re", "h_im", "delta_re", "delta_im"):
                x = np.array([r[feature] for r in values])
                core, shell, exterior = shapley(x, (1, 2, 4))
                effects.append(dict(mesh=mesh, mask=p, feature=feature, change=x[-1]-x[0],
                                    core=core, shell=shell, exterior=exterior))
    return rows, effects


def independent_reference(arrays):
    """Switch the uniform reference as a fourth input, without making it heterogeneous."""
    rows, effects = [], []
    for j, mesh in enumerate(MESHES):
        raw = arrays["raw"][j]
        for k, p in enumerate(regional.PROFILES):
            series = np.concatenate([raw[[1]], arrays["controls"][j, k], raw[[p]]], axis=0)
            corrected = series+(arrays["mac"][j, 1]-raw[1])
            values = []
            for i in range(16):
                reference = corrected[7 if i & 8 else 0, 0]
                item = response(*v(corrected[i & 7, 1:]@np.linalg.inv(reference)))
                rows.append(dict(mesh=mesh, mask=p, zone=i & 7, reference=p if i & 8 else 1, **item))
                values.append(item)
            for feature in ("delta_b", "delta_b2", "h_re", "h_im", "delta_re", "delta_im"):
                x = np.array([r[feature] for r in values])
                core, shell, exterior, bg = shapley(x, (1, 2, 4, 8))
                effects.append(dict(mesh=mesh, mask=p, feature=feature, change=x[-1]-x[0],
                                    core=core, shell=shell, exterior=exterior, background=bg))
    return rows, effects


def zones():
    x, y = geometry.unit_centroids_mm()
    a, b, *_ = geometry.get_device_boundaries(DEV)
    t, r = np.arctan2(y, x), np.hypot(x, y)
    u = (r-a(t))/(b(t)-a(t))
    groups = np.full(2500, "exterior", dtype="<U8")
    groups[CORE.ravel()] = "core"
    for k, name in enumerate(("inner", "middle", "outer")):
        groups[(SHELL & (u >= k/3) & (u < (k+1)/3)).ravel()] = name
    return groups


def attributions(arrays, measured):
    edits, shells, count_table, changes = [], [], [], []
    zone = zones()
    active = arrays["cells"]
    pairs = maps()[0]
    for j, m in enumerate(MESHES):
        raw = arrays["raw"][j]
        direct = dict(zip(MEASURED, arrays["mac"][j], strict=True))
        # Finite layout attribution anchored to the measured H at each state.
        for mask, s in MEASURED.items():
            d = arrays["layout"][j, mask]
            terms = v(d@np.linalg.inv(direct[mask][0]))
            jump = v((raw[mask, 2]-raw[mask, 1])@np.linalg.inv(direct[mask][0]))
            np.testing.assert_allclose(terms.sum(axis=1), jump, rtol=0., atol=2.e-10)
            h = v(measured[m, s][0])
            q = h+jump
            vec = terms.mean(axis=0)
            factors = prod(h+q, terms)/(abs(h)+abs(q))
            if abs(factors.mean(axis=0).sum()-(abs(q)-abs(h))) > 2.e-10:
                raise ArithmeticError("Nonclosing nonconformal terms")
            for k, cell in enumerate(active):
                edits.append(dict(mesh=m, mask=mask, cell=cell, zone=zone[cell],
                                  before=pairs[NAMES[1]][0].flat[cell], after=pairs[NAMES[2]][0].flat[cell],
                                  re=vec[k].real, im=vec[k].imag, norm=abs(vec[k]),
                                  forward=factors[0, k], backward=factors[1, k], delta_b=factors[:, k].mean()))

        # Process localization for full, with the direct +5 wall as the anchor.
        a = direct[1]
        b = a+raw[15]-raw[1]
        ca, cb = a[1]@np.linalg.inv(a[0]), b[1]@np.linalg.inv(b[0])
        db, da = arrays["flow_shift"][j, :2]
        forward = v((da[0]-ca@db[0])@np.linalg.inv(b[0]))
        backward = v((da[1]-cb@db[1])@np.linalg.inv(a[0]))
        net = (forward+backward)/2
        numerator = .5*(v(da[0]@np.linalg.inv(b[0]))+v(da[1]@np.linalg.inv(a[0])))
        dh = v(cb)-v(ca)
        np.testing.assert_allclose([forward.sum(), backward.sum()], dh, rtol=0., atol=2.e-10)
        projected = prod(dh, net)/abs(dh)
        for group in ("core", "inner", "middle", "outer", "exterior", "shell", "edits", "all"):
            ix = zone == group
            if group == "shell":
                ix = SHELL.ravel()
            elif group == "edits":
                ix[active] = True
            elif group == "all":
                ix[:] = True
            z = net[ix].sum()
            device = numerator[ix].sum()
            shells.append(dict(mesh=m, zone=group, count=ix.sum(), sum_norm=abs(net[ix]).sum(), norm=abs(z),
                               device_re=device.real, device_im=device.imag, bg_re=(z-device).real, bg_im=(z-device).imag,
                               re=z.real, im=z.imag, projected=projected[ix].sum(), fraction=projected[ix].sum()/abs(dh),
                               fwd=prod(dh, forward[ix].sum())/abs(dh), rev=prod(dh, backward[ix].sum())/abs(dh)))
        counts = arrays["counts"][j, :, 1].astype(int)
        sealed = arrays["sealed"][j, :, 1].astype(int)
        for mask in range(16):
            diff = counts[mask]-counts[1]
            changed = np.any(diff != 0, axis=1)
            count_table.append(dict(mesh=m, mask=mask, changed=changed.sum(), shell=(changed & SHELL.ravel()).sum(),
                                    edited=changed[active].sum(), p_delta=diff[:, 0].sum(),
                                    u_delta=diff[:, 1].sum(), v_delta=diff[:, 2].sum(), sealed=sealed[mask].sum()))
        for i in range(2500):
            diff = counts[15, i]-counts[1, i]
            changes.append(dict(mesh=m, cell=i, zone=zone[i], edited=int(i in active),
                                re=net[i].real, im=net[i].imag, projected=projected[i],
                                p_delta=diff[0], u_delta=diff[1], v_delta=diff[2]))
    return edits, shells, count_table, changes


def tables(dest):
    with np.load(dest/ARCHIVE, allow_pickle=False) as z:
        data = dict(z)
    check(data)
    measured = direct()
    pairs, splits = measured_rows(measured)
    states, effects, errors = factorial(data, measured)
    edits, shells, count_table, changes = attributions(data, measured)
    sector, sector_effects = spatial_controls(data)
    uniform, uniform_effects = independent_reference(data)
    return dict(direct=pairs, losses=losses(), split=splits, states=states, effects=effects, errors=errors,
                edits=edits, regions=shells, counts=count_table, map=changes,
                sector=sector, sector_effects=sector_effects, uniform=uniform, uniform_effects=uniform_effects)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if not args.offline:
        collect(args.root.resolve(), dest)
    for name, rows in tables(dest).items():
        write_table(dest/f"bridge_gain_{name}.csv", rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
