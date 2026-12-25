"""Three-factor decompositions of old paired R6 errors. No optimization or MAC jobs."""

from itertools import permutations
import math
import numpy as np
from .active_mech_fields import CAL, CLOAK, ROTOR, DEVICES, LOCK, MESHES, DATA, name, series, masks, process
from .reserve_model import EPS, TOL, read, write_table, scale, calibration
from .reserve_analysis import records

BANDS = ("near", "middle", "far")


def shapley(evaluate):
    """Subtract predicted background/control/increment inputs, in all six orders."""
    values = [evaluate(i & 1, (i >> 1) & 1, i >> 2) for i in range(8)]
    marginal = []
    for order in permutations(range(3)):
        add = np.zeros(3)
        i = 0
        for k in order:
            j = i + (1 << k)
            add[k] = values[j] - values[i]
            i = j
        marginal.append(add)
    v = np.array(marginal)
    return values[0], values[-1], v.mean(axis=0), np.ptp(v, axis=0)


def unit(G):
    eig, dirs = np.linalg.eigh(G)
    if eig[0] <= 0:
        raise ValueError("Degenerate positive Gram matrix")
    return (dirs / np.sqrt(eig)) @ dirs.T


def cloak(qr, b, h, x):
    B, H, D = [qr[:, :, 2 * i : 2 * i + 2].reshape(-1, 2) for i in (b, 2 + h, 4 + x)]
    W = unit(B.T @ B)
    R, dR = H @ W, D @ W
    z = R + dR
    l0, v0 = np.linalg.eigh(R.T @ R)
    l1, v1 = np.linalg.eigh(z.T @ z)
    E, EH = np.sqrt(l1[1]), np.sqrt(l0[1])
    u = v0[:, 1]
    a = (R @ u).reshape(3, -1)
    d = (dR @ u).reshape(3, -1)
    angle = math.acos(min(1.0, abs(v1[:, 1] @ u)))
    rho = (l1[1] - l1[0]) * np.sin(angle) ** 2 / (E + EH)
    cross = 2 * np.sum(a * d, axis=1) / (E + EH)
    quad = np.sum(d * d, axis=1) / (E + EH)
    if abs(E - EH - (cross + quad).sum() - rho) > 1.0e-12:
        raise ArithmeticError("Cloak energy identity")
    return (
        E,
        EH,
        dict(
            delta=E - EH,
            cross=cross.sum(),
            quad=quad.sum(),
            switch=rho,
            turn_deg=np.rad2deg(angle),
            spread_H=l0[1] - l0[0],
            spread_X=l1[1] - l1[0],
            least_ratio=l0[0] / l0[1],
            power_D=np.linalg.norm(dR),
            **dict(zip(BANDS, cross + quad, strict=True)),
        ),
    )


def coupled(means, s, gap=True):
    _, _, h, g, _ = process(s)
    depth = (h + g) / 800.0
    a = (g / (h + g)) ** 3 if gap else 0.0
    r = depth**2 / 12.0
    K = means[0]
    eye = np.eye(2)
    V = (1 - a) * np.linalg.inv(eye - a / r * K)
    out = means[1:] @ V
    # The radial sums are normalized by total core size.
    w = [q.sum() for q in masks(ROTOR)]
    coeff = np.array([1.0, *(np.asarray(w) / sum(w))])
    out += coeff[:, None, None, None] * r * (eye - V)
    np.testing.assert_allclose(out[0], out[1:].sum(axis=0), rtol=0.0, atol=1.0e-13)
    return depth * out


def z(C):
    return 0.5 * ((C[..., 0, 0] + C[..., 1, 1]) + 1j * (C[..., 1, 0] - C[..., 0, 1]))


def rotor(core, b, h, x):
    inv = np.linalg.inv(core[0, b])
    zh = z(core[0, 2 + h] @ inv)
    w = z((core[:, 4 + x] - core[:, 2 + x]) @ inv)
    ratio = w / zh
    a, t = ratio[0].real, ratio[0].imag
    zx = zh * (1 + ratio[0])
    theta0 = np.pi / 3
    args = np.angle(np.array([zh, zx]) * np.exp(-1j * theta0))
    H, X = 2 * abs(np.sin(args * 0.5))
    if not (np.all(args < 0) and np.all(args > -np.pi / 2) and abs(t) > 1.0e-10):
        raise ArithmeticError("Unexpected branch in rotor diagnostics")
    k = (X - H) / t
    if abs(float((k * ratio[1:].imag).sum()) - (X - H)) > 1.0e-12:
        raise ArithmeticError("Phase identity")
    return (
        np.rad2deg(abs(args[1])),
        np.rad2deg(abs(args[0])),
        dict(
            delta=X - H,
            t=t,
            a=a,
            k=k,
            phase=np.rad2deg(math.atan2(t, 1 + a)),
            orientation=np.rad2deg(np.angle(zh)),
            norm_H=abs(zh),
            re=w[0].real,
            im=w[0].imag,
            bx=(1 / zh).real,
            by=(1 / zh).imag,
            **dict(zip(BANDS, k * ratio[1:].imag, strict=True)),
        ),
    )


def bound_cloak(qr):
    """Bound on control substitution error. Candidate MAC increment needed ex post."""

    def matrix(k):
        return qr[:, :, 2 * k : 2 * k + 2].reshape(-1, 2)

    V = unit(matrix(1).T @ matrix(1))
    return np.linalg.norm((matrix(5) - matrix(4)) @ V, 2)


def bound_rotor(core):
    """Phase cone at the direct candidate. Requires direct core observations ex post."""
    inv = np.linalg.inv(core[0, 1])
    Zh = z(core[0, 3] @ inv)
    P = Zh + z((core[0, 4] - core[0, 2]) @ inv)
    M = z(core[0, 5] @ inv)
    r = abs(P - M) / abs(M)
    return math.asin(r) if r < 1.0 else 2.0


def audit(mean, qr, d, s):
    U = scale(s)
    if d == CLOAK:
        op = lambda b, h, x: cloak(qr, b, h, x)
        bound = U * bound_cloak(qr)
        integral = False
        plain = op
    else:
        fresh = coupled(mean, s)
        raw = coupled(mean, s, False)
        op = lambda b, h, x: rotor(fresh, b, h, x)
        bound = U * bound_rotor(fresh)
        plain = lambda b, h, x: rotor(raw, b, h, x)
        integral = True
    p, q, shift, spread = shapley(lambda *args: U * op(*args)[2]["delta"])
    r, y, j, _ = shapley(lambda *args: U * plain(*args)[2]["delta"]) if integral else (p, q, shift, spread)
    ep, ea = [op(i, i, i) for i in (0, 1)]
    if abs(q - p - shift.sum()) > 1.0e-10:
        raise ArithmeticError("Path sum")
    controls = U * op(1, 1, 0)[2]["delta"]
    if abs(controls - q) > bound + 1.0e-10:
        raise ArithmeticError("Control substitution bound")
    summary = dict(
        pred=p,
        direct=q,
        residual=q - p,
        controls=controls,
        controls_bound=bound,
        background=shift[0],
        common=shift[1],
        increment=shift[2],
        order_span=spread.max(),
        nogap_residual=y - r,
        closure=(q - p) - (y - r),
        nogap_increment=j[2],
        inc_pred=ep[1],
        inc_direct=ea[1],
        F_pred=ep[0],
        F_direct=ea[0],
        **{k: U * (ea[2][k] - ep[2][k]) for k in BANDS},
    )
    detail = dict()
    for i, j in zip(("p", "m"), (ep[2], ea[2]), strict=True):
        detail.update({i + "_" + k: x for k, x in j.items()})
    if integral:
        mid = lambda k: (ep[2][k] + ea[2][k]) * 0.5
        change = lambda k: ea[2][k] - ep[2][k]
        pieces = dict(
            trace=U * mid("k") * change("re") * mid("by"),
            skew=U * mid("k") * change("im") * mid("bx"),
            denominator=U * mid("k") * (mid("re") * change("by") + mid("im") * change("bx")),
            secant=U * mid("t") * change("k"),
        )
        if abs(sum(pieces.values()) - (q - p)) > 1.0e-10:
            raise ArithmeticError("Phase decomposition")
        detail.update(pieces)
    return summary, detail


TRAIN = "mix_minus_1560_80"
CHECKS = ("mix_minus_1560_0", "mix_minus", "mix_minus_1640_80")
NEGATIVE = ("mix_plus", "plus2_random2")


def archive():
    """Original matched estimates by key, plus direct measurements preceding or replacing them."""
    estimates, direct = {}, {}
    for prefix in ("coop", "bridge", "reserve"):
        for q in read(DATA / (prefix + "_panel.csv")):
            d, s = q["device"], q["scenario"]
            if d not in DEVICES:
                continue
            i = d, q["key"], int(q["mesh"]), s
            f = float(q["estimate_E"]) if d == CLOAK else abs(60.0 - float(q["estimate_angle_deg"]))
            estimates[i] = f
    for q in records("matched"):
        if q["method"] != "prediction":
            i = q["device"], q["key"], int(q["mesh"]), q["scenario"]
            direct[i] = float(q["F"])
    for kind in ("critical", "stress", "followup"):
        for q in records(kind):
            i = q["device"], q["key"], int(q["mesh"]), q["scenario"]
            direct[i] = float(q["F"])
    return estimates, direct


def inputs(bank, d, v, m, s):
    k = name(d, v, m, s)
    return bank[k + "_mean"], bank[k + "_qr"] if d == CLOAK else None, bank[k + "_key"]


def transfer(bank, summary):
    """The target geometry uses the same nominal MAC as its training counterpart."""
    index = {(q["variant"], q["mesh"], q["scenario"]): q for q in summary if q["device"] == ROTOR}
    cols = ("pred", "controls", "scalar", "normalized", "swap", "field", "field_controls")
    data = []
    for (v, m, s), r in index.items():
        if s not in (*CHECKS, *NEGATIVE):
            continue
        a = index[v, m, TRAIN]
        wrong = index[v, sum(MESHES) - m, TRAIN]
        raw, _, keys = inputs(bank, ROTOR, v, m, s)
        old, _, old_keys = inputs(bank, ROTOR, v, m, TRAIN)
        if r["key"] != a["key"] or r["key"] != wrong["key"] or not np.array_equal(keys, old_keys):
            raise ArithmeticError("Cross-geometry residual transfer")
        pred = raw.copy()
        pred[:, ::2] += old[:, 1::2] - old[:, ::2]
        # The paired increment uses only the candidate forecast, never target MAC.
        c = coupled(pred, s)
        field = scale(s) * rotor(c, 0, 0, 0)[2]["delta"]
        controls = scale(s) * rotor(c, 1, 1, 0)[2]["delta"]
        q = dict(
            device=ROTOR,
            mesh=m,
            variant=v,
            key=r["key"],
            scenario=s,
            same_plan=int(s in CHECKS),
            anchor=TRAIN,
            anchor_residual=a["residual"],
            direct=r["direct"],
            pred=r["pred"],
            controls=r["controls"],
            scalar=r["pred"] + a["residual"],
            normalized=r["pred"] + a["residual"] * scale(s) / scale(TRAIN),
            swap=r["pred"] + wrong["residual"],
            field=field,
            field_controls=controls,
            field_controls_bound=scale(s) * bound_rotor(c),
        )
        if abs(controls - r["direct"]) > q["field_controls_bound"] + 1.0e-10:
            raise ArithmeticError("Transferred phase bound")
        for k in cols:
            q[k + "_ae"] = abs(q[k] - q["direct"])
        data.append(q)
    return data


def control_study(rows):
    """Two original controls for calibration, only fresh geometries for evaluation."""
    out = []
    for d in DEVICES:
        pool = [q for q in rows if q["device"] == d]
        train = [q for q in pool if q["variant"] in ("elite", "buffer") and q["scenario"] in CAL]
        test = [
            q
            for q in pool
            if q["variant"] not in ("elite", "buffer")
            and q["scenario"] not in CAL
            and (d == CLOAK or q["scenario"] in (LOCK[d], "mix_minus", "plus2_random2"))
        ]
        if (len(train), len(test)) != (8, 44 if d == CLOAK else 36):
            raise ValueError("Unexpected split")
        if {q["key"] for q in train} & {q["key"] for q in test}:
            raise ValueError("Leaked geometries")
        for mode in ("pred", "controls"):
            smaller = max([0.0] + [q["direct"] - q[mode] for q in train])
            for radius, b in (("none", 0.0), ("original", calibration(d)[0][1]), ("two_layouts", smaller)):
                pred = np.array([q[mode] for q in test])
                obs = np.array([q["direct"] for q in test])
                ok = pred + b <= EPS + 10 * TOL
                actual = obs <= EPS + 10 * TOL
                out.append(
                    dict(
                        device=d,
                        estimate=mode,
                        radius=radius,
                        b=b,
                        n=len(test),
                        mae=np.mean(abs(obs - pred)),
                        worst=np.max(abs(obs - pred)),
                        covered=int((obs - pred <= b + 10 * TOL).sum()),
                        passes=int(actual.sum()),
                        false_accept=int(np.sum(ok & ~actual)),
                        false_reject=int(np.sum(~ok & actual)),
                    )
                )
    return out


def summary_tables(bank):
    estimated, direct = archive()
    effects, details = [], {CLOAK: [], ROTOR: []}
    for d in DEVICES:
        for m in MESHES:
            for s, names in series(d):
                for v in names[1:]:
                    mean, qr, ids = inputs(bank, d, v, m, s)
                    data, detail = audit(mean, qr, d, s)
                    idx = dict(device=d, mesh=m, scenario=s, variant=v, key=str(ids[1]), ref=str(ids[0]))
                    discrepancy = max(
                        abs(obs[d, ids[i], m, s] - data[prefix + suffix])
                        for obs, suffix in ((estimated, "pred"), (direct, "direct"))
                        for i, prefix in enumerate(("inc_", "F_"))
                    )
                    if not discrepancy < 1.0e-10:
                        raise ArithmeticError(f"Mismatched original fields {idx} {discrepancy}")
                    b = calibration(d)[0][1]
                    effects.append(
                        dict(
                            **idx,
                            **data,
                            allowance=b,
                            speed=scale(s),
                            covered=int(data["residual"] <= b + 10 * TOL),
                            raw=int(data["pred"] <= EPS + 10 * TOL),
                            guarded=int(data["pred"] + b <= EPS + 10 * TOL),
                            passed=int(data["direct"] <= EPS + 10 * TOL),
                            source_error=discrepancy,
                        )
                    )
                    details[d].append(dict(**idx, **detail))
    ablation = transfer(bank, effects)
    if [len(x) for x in (effects, details[CLOAK], details[ROTOR], ablation)] != [216, 88, 128, 80]:
        raise ArithmeticError("Incomplete historical study")
    return dict(
        effects=effects,
        cloak=details[CLOAK],
        rotor=details[ROTOR],
        transfer=ablation,
        controls=control_study(effects),
    )


def tables():
    with np.load(DATA / "active_mech_witness.npz", allow_pickle=False) as bank:
        return summary_tables(bank)


if __name__ == "__main__":
    for k, q in tables().items():
        write_table(DATA / f"active_mech_{k}.csv", q)
        print(k, len(q))
