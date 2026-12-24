"""Frozen-channel reachability tests for all concentrator designs, independent of ranking."""
import numpy as np
from .bridge_analysis import DATA, VARIANTS, MESHES, STATE, gather, write_table, EPS, scale
from .bridge_model import MIX, SHELL, prev

GROW = ("plus5", MIX, "mix_plus_1560_80", SHELL, STATE)


def interval(E, b, theta, target, limit, fcap):
    """Allowed positive gain k given E, b and angle. The cone boundary k=0 is open."""
    if E > limit:
        return None
    h = np.sqrt((limit-E)*(limit+E))-b
    z = abs(target*np.sin(theta))
    if h < z:
        return None
    radius = np.sqrt((h-z)*(h+z))
    c = target*np.cos(theta)
    hi = c+radius
    if hi <= b:
        return None
    lo = max(b, c-radius)
    bounds = max(0., target-fcap, np.sqrt((lo-b)*(lo+b))), min(target+fcap, np.sqrt((hi-b)*(hi+b)))
    if bounds[1] < bounds[0] or bounds[1] <= 0.:
        return None
    return bounds


def integrate(dest=DATA):
    data = gather(dest)[1]
    rows, capacity = [], []
    with np.load(dest/"bridge_observations.npz") as goals:
        for d in ("comp_conc", "circ_conc"):
            target = goals[d+"__goal"][0, 0]
            for v in VARIANTS:
                for j, m in enumerate(MESHES):
                    short = data[d, v, m, "short160"]["gain"]
                    aim = prev.constants(d)[-1][j] if d == "comp_conc" else target
                    need = max(0., aim-short)
                    for eps in (0., EPS):
                        for s in GROW:
                            q = data[d, v, m, s]
                            ref = data[d, "inc", m, s]
                            b, k, E = q["b"], q["gain"], q["E"]
                            theta = np.deg2rad(q["angle_deg"])
                            tau = ref["L"]+eps/scale(s)
                            cap = ref["F"]+eps/scale(s)

                            def loss(gain):
                                u = np.hypot(gain, b)*np.exp(1j*theta)
                                return np.hypot(E, abs(u-target)+b)

                            if abs(loss(k)-q["L"]) > 1.e-10:
                                raise ArithmeticError("Inconsistent gain decomposition")
                            limits = interval(E, b, theta, target, tau, cap)
                            before = q["L"] <= tau+1.e-11 and q["F"] <= cap+1.e-11
                            vt = loss(k+need)
                            after = vt <= tau+1.e-11 and abs(k+need-target) <= cap+1.e-11
                            if limits is None:
                                if before or after:
                                    raise ArithmeticError("Empty interval")
                            else:
                                low, high = limits
                                for g, ok in ((k, before), (k+need, after)):
                                    if ok != (low-1.e-11 <= g <= high+1.e-11):
                                        raise ArithmeticError("Interval mismatch")
                            rows.append(dict(device=d, variant=v, mesh=m, eps=eps, scenario=s, key=q["key"],
                                L=q["L"], E=E, J=q["J"], b=b, gain=k, angle_deg=q["angle_deg"], maxL=tau, cap=cap,
                                need=need, virtual_L=vt, before=int(before), after=int(after),
                                dyad=(b*b-ref["b"]**2)/ref["L"]**2,
                                lo=limits[0]-k if limits else "", hi=limits[1]-k if limits else ""))
                        for n in (4, 5):
                            block = rows[-5:][:n]
                            ok = all(q["before"] for q in block)
                            valid = all(q["hi"] != "" for q in block)
                            worst = min(block, key=lambda q: q["hi"]) if valid else None
                            lower = max(0., max(q["lo"] for q in block)) if valid else None
                            reachable = ok and all(q["after"] for q in block)
                            if reachable != (ok and need <= worst["hi"]+1.e-11):
                                raise ArithmeticError("Common gain shift test")
                            capacity.append(dict(device=d, variant=v, mesh=m, eps=eps, growth=n,
                                key=block[0]["key"], short=short, aim=aim, need=need, before=int(ok),
                                lowest=lower if valid else "", highest=worst["hi"] if valid else "",
                                limiting=worst["scenario"] if valid else "", reachable=int(reachable),
                                peak_debt=max(0., max(q["dyad"] for q in block)),
                                compensation=max(0., need-worst["hi"]) if ok else ""))
    return rows, capacity


if __name__ == "__main__":
    for name, table in zip(("shift", "capacity"), integrate(), strict=True):
        write_table(DATA/f"bridge_{name}.csv", table)
