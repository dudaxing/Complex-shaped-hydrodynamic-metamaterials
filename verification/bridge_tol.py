"""Historical velocity-equivalent non-inferiority thresholds. No candidate is selected."""
import math

from .coop_analysis import ALL, DATA, DIMS, MESHES, ORDER, SOURCES, STARTS, read, records, write_table
from .coop_challenge import LAYERS
from .floor_panel import process
from .guard_model import function
from .tol_response import PITCH, Q

VARIANTS = (*STARTS, *SOURCES)
SUPPORT = LAYERS["plus17"]
CHECKS = ("minus5", "mix_minus_1560_0", "mix_plus_1640_0", "mix_plus_1560_80", "plus2_shell")
REFERENCE = dict(comp_conc="full", circ_cloak="fixed_refine", comp_cloak="coop_refine",
                 circ_conc="full", circ_rot="fixed_refine", comp_rot="full")
METRICS = ("L", "F")
WIDTH = 50*PITCH  # m
LIMIT = .1        # um/s, a sensitivity setting, not an instrument specification
GRID = (0., .025, .05, LIMIT, .2, .5, 1.)


def velocity(scenario):
    """Superficial velocity in um/s at the specified power-conjugate flow."""
    _, _, h, g, scale = process(scenario)
    if scale != 1 or h <= 0 or g < 0 or Q <= 0 or WIDTH <= 0:
        raise ValueError("Undefined velocity scale")
    return Q*1.e12/(WIDTH*(h+g))


def equivalent(device, metric, value):
    if metric not in METRICS or device not in ORDER or not (0 <= value < math.inf):
        raise ValueError("Invalid observation")
    if metric == "F" and device.endswith("rot"):
        if value > 180:
            raise ValueError("Expected unsigned shortest angle in degrees")
        return 2.*math.sin(math.radians(value)/2.)
    return value


def angle_limit(reference, allowance):
    """Largest permitted absolute angular error; allowance is dimensionless."""
    if not 0. <= reference <= 180. or not 0 <= allowance < math.inf:
        raise ValueError("Invalid angular bound")
    return math.degrees(2.*math.asin(min(1., math.sin(math.radians(reference)/2.)+.5*allowance)))


def scales():
    for s in ALL:
        _, _, h, g, _ = process(s)
        u = velocity(s)
        a = LIMIT/u
        yield dict(scenario=s, height_um=h, gap_um=g, depth_um=h+g, U_um_s=u,
                   tolerance_um_s=LIMIT, delta_scalar=a, delta_deg_at_0=angle_limit(0., a),
                   delta_deg_at_5=angle_limit(5., a)-5.)


def verify_anchors():
    """Recover each historical two-metric winner with the seven-axis score."""
    rows = records("revised_union")
    ref = {}
    for d in ORDER:
        panel = [r for r in rows if r["stage"] == "panel" and r["device"] == d]
        nominal = next(r for r in panel if r["name"] == "full")
        peak = next(r for r in rows if r["device"] == d and r["stage"] == "train" and r["name"] == "full")
        admissible = []
        for r in panel:
            n, w, s, x, p, a, q = (float(r[k]) for k in DIMS)
            n /= float(nominal["N"])
            w /= float(peak["W"])
            score = max(n, w, s, x, p, q)+.24*n+.40*w+.38*s+.15*x+.20*p+.24*a+.23*q
            strict = max(float(r["hard"]), float(r["Z"]), p) <= 1.+1.e-10
            if strict != int(r["strict"]) or abs(score-float(r["score"])) > 1.e-10:
                raise ArithmeticError("Changed historical criteria")
            if strict:
                admissible.append((score, n, w, s, x, p, a, q, r["name"], r["key"]))
        *_, name, key = min(admissible)
        if name != REFERENCE[d]:
            raise ValueError("Changed reference")
        ref[d] = key
    return ref


def observations():
    """Assemble measured and predicted responses with the same geometry identifiers."""
    def index(row):
        return row["device"], row["variant"], int(row["mesh"]), row["scenario"]

    raw = {}
    for name in ("floor_panel", "coop_panel"):
        for r in read(DATA/f"{name}.csv"):
            idx = index(r)
            if idx in raw:
                raise ValueError("Repeated observation")
            raw[idx] = r
    bank = {}
    for q in records("matched"):
        idx = index(q)
        d, _, _, s = idx
        r = raw[idx]
        _, _, h, g, _ = process(s)
        if (idx in bank or r["key"] != q["key"] or
                (int(r["height_um"]), int(r["gap_um"])) != (h, g) or
                (s in SUPPORT) != (q["method"] != "prediction")):
            raise ValueError("Mismatched control, geometry or support")
        for k, row, prefix in (("actual", q, ""), ("estimate", r, "estimate_")):
            e, j, a, gain = (float(row[prefix+u]) for u in ("E", "J", "angle_deg", "gain"))
            loss = float(row[prefix+"L"])
            f = float(function(d, e, a, gain))
            if (abs(loss-math.hypot(e, j)) > 1.e-10 or
                    (k == "actual" and abs(f-float(q["F"])) > 1.e-10)):
                raise ArithmeticError("Inconsistent metric")
            # Use the recorded values for the comparison after checking their definition.
            q[k] = {"L": loss, "F": f if k == "estimate" else float(q["F"])}
        bank[idx] = q
    expected = {(d, v, m, s) for d in ORDER for v in VARIANTS for m in MESHES for s in ALL}
    if set(bank) != expected or set(raw) != expected:
        raise ValueError("Incomplete historical study")
    return bank


def paired(bank, d, v, m, metric, errors):
    """Differences, corresponding support and held-out paired scales for one mesh and metric."""
    direct, forecast, transfer = {}, {}, {}
    ref = REFERENCE[d]
    for s in ALL:
        candidate, control = bank[d, v, m, s], bank[d, ref, m, s]
        if candidate["method"] != control["method"]:
            raise ValueError("Mismatched response channels")

        def change(key):
            return velocity(s)*(equivalent(d, metric, candidate[key][metric]) -
                                equivalent(d, metric, control[key][metric]))
        delta = change("actual")
        estimate = change("estimate")
        if s in SUPPORT:
            direct[s] = delta
            if s in CHECKS:
                transfer[s] = (delta, estimate, abs(estimate-delta))
        else:
            if abs(estimate-delta) > 1.e-10:
                raise ArithmeticError("Unverified prediction")
            forecast[s] = delta
    if (len(direct), len(forecast), len(transfer)) != (17, 40, 5):
        raise ArithmeticError("Changed comparison support")
    for s, (measured, estimate, error) in transfer.items():
        other = max(z[2] for u, z in transfer.items() if u != s)
        errors.append(dict(device=d, variant=v, reference=ref, mesh=m, metric=metric, scenario=s,
                           direct_delta=measured, prediction_delta=estimate, error=error,
                           other4_max=other, exceeds_other4=int(error > other+1.e-12),
                           direct_pass=int(measured <= LIMIT), predicted_pass=int(estimate <= LIMIT)))
    first = max(direct, key=direct.get)
    second = max(forecast, key=forecast.get)
    case = max(transfer, key=lambda s: transfer[s][2])
    scale = transfer[case][2]
    a, b = direct[first], forecast[second]
    critical = first if a >= b else second
    return dict(device=d, variant=v, reference=ref, mesh=m, metric=metric, highest=max(a, b),
                active=critical, method=bank[d, v, m, critical]["method"], direct_max=a, direct_case=first,
                forecast_max=b, forecast_case=second, scale=scale, scale_case=case, margin=LIMIT-max(a, b),
                forecast_margin=LIMIT-b, budget_ratio=(LIMIT-b)/scale if scale > 0 else "",
                lower=max(a, b-scale), upper=max(a, b+scale),
                n_regress=sum(x > 0 for x in (*direct.values(), *forecast.values())),
                n_exceed=sum(x > LIMIT for x in (*direct.values(), *forecast.values())))


def limits(bank, anchors, bounds, errors):
    out = []
    for d in ORDER:
        for v in VARIANTS:
            ref = REFERENCE[d]
            key, = {bank[d, v, m, s]["key"] for m in MESHES for s in ALL}
            if (v == ref) != (key == anchors[d]):
                raise ValueError("Mismatched reference key")
            group = [paired(bank, d, v, m, k, errors) for m in MESHES for k in METRICS]
            bounds.extend(group)
            top = max(group, key=lambda r: r["highest"])
            low = max(q["lower"] for q in group)
            high = max(q["upper"] for q in group)
            supported = max(q["direct_max"] for q in group)
            signed = top["highest"]
            critical = max(0., signed)
            ratios = [q["budget_ratio"] for q in group if q["budget_ratio"] != ""]
            passed = critical <= LIMIT
            out.append(dict(device=d, variant=v, key=key, reference=ref, reference_key=anchors[d],
                            tau=critical, signed=signed, metric=top["metric"], mesh=top["mesh"],
                            active=top["active"], method=top["method"],
                            **{"max_"+k: max(q["highest"] for q in group if q["metric"] == k) for k in METRICS},
                            **{f"tau{m}": max(0., max(q["highest"] for q in group if q["mesh"] == m))
                               for m in MESHES},
                            tau_supported=max(0., supported), tau_lower=max(0., low), tau_upper=max(0., high),
                            margin=LIMIT-signed, budget_ratio=min(ratios) if ratios and passed else "",
                            pass_zero=int(critical == 0.), pass_limit=int(passed), pass_stress=int(high <= LIMIT),
                            pass_supported=int(supported <= LIMIT), n_regress=sum(q["n_regress"] for q in group),
                            n_exceed=sum(q["n_exceed"] for q in group)))
    return out


def paths(rows):
    for d in (*ORDER, "all"):
        block = [r for r in rows if d == "all" or d == r["device"]]
        for t in sorted({*GRID, *(r["tau"] for r in block)}):
            selected = [r for r in block if r["tau"] <= t]
            yield dict(device=d, tolerance=t, fixed=int(t in GRID), labels=len(block),
                       pass_L=sum(r["max_L"] <= t for r in block), pass_F=sum(r["max_F"] <= t for r in block),
                       pass30=sum(r["tau30"] <= t for r in block), pass40=sum(r["tau40"] <= t for r in block),
                       pass_supported=sum(r["tau_supported"] <= t for r in block),
                       pass_lower=sum(r["tau_lower"] <= t for r in block), pass_both=len(selected),
                       pass_upper=sum(r["tau_upper"] <= t for r in block),
                       unique=len({r["key"] for r in selected}))


def compute():
    bank, anchors = observations(), verify_anchors()
    bounds, errors = [], []
    rows = limits(bank, anchors, bounds, errors)
    return dict(units=list(scales()), thresholds=rows, bounds=bounds, error=errors, path=list(paths(rows)))


if __name__ == "__main__":
    for stem, table in compute().items():
        write_table(DATA/f"bridge_tol_{stem}.csv", table)
        print(stem, len(table))
