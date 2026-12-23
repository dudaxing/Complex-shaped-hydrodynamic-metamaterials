"""Per-case a posteriori estimates, plus finite-difference checks of functional derivatives."""
import numpy as np
from .guard_model import PRIORITY, SLOTS, function, reference, reduce_cases, TOL
from .joint_search import CASES
from .fab_panel import DATA, read
from .tol_response import write_table


def split(z, target):
    x, y, w = z[:3]
    return np.array([[x, y], [y, w]]), z[3:].reshape(2, 2)+target


def exterior(A):
    return np.sqrt(max(0., np.linalg.eigvalsh(A)[1]))


def polar(C):
    x, y, w, p = C.ravel()
    return .5*np.array([x+p, w-y]), .5*np.array([x-p, w+y])


def field_features(z, target):
    A, C = split(z, target)
    u, v = polar(C)
    return np.array([exterior(A), np.arctan2(u[1], u[0]), np.sqrt(np.linalg.det(C)), np.linalg.norm(v)])


def derivatives(z, dz, target):
    A, C = split(z, target)
    H, D = split(dz, np.zeros_like(target))
    u, v = polar(C)
    a, b = polar(D)
    lam, V = np.linalg.eigh(A)
    if lam[1]-lam[0] <= 1.e-16 or lam[1] <= 0 or np.linalg.norm(v) < 1.e-12:
        raise ValueError("Derivative requires simple positive exterior eigenvalue and nonzero b")
    e = V[:, 1]
    return np.array([e@H@e/(2*np.sqrt(lam[1])), (u[0]*a[1]-u[1]*a[0])/(u@u),
                     .5*np.sqrt(np.linalg.det(C))*np.trace(np.linalg.solve(C, D)), v@b/np.linalg.norm(v)])


def finite_difference(search, obs):
    """Directional derivatives in observable space. No finite differences through the PDE here."""
    rows = []
    for d in PRIORITY:
        q = next(x for x in search if x["device"] == d and x["slot"] == "robustness")
        start = q["start"]+("_00" if int(q["stage"]) == 0 else "_08")
        goal = obs[d+"__goal"]
        base = obs[d+"__"+start+"__z"]
        direction = obs[d+"__"+q["label"]+"__tangent"]-base
        for i, (m, scenario) in enumerate(CASES):
            u, v = polar(split(base[i], goal)[1])
            dv = polar(split(direction[i], np.zeros((2, 2)))[1])[1]
            A = split(base[i], goal)[0]
            H = split(direction[i], np.zeros_like(goal))[0]
            # Scale the test perturbation to stay away from nonsmooth points.
            scale = min(1., .2*np.linalg.norm(v)/max(np.linalg.norm(dv), 1.e-18),
                        .1*np.diff(np.linalg.eigvalsh(A))[0]/max(np.linalg.norm(H, 2), 1.e-18))
            z, dz = base[i], scale*direction[i]
            analytic = derivatives(z, dz, goal)
            for h in (.5, .25, .125, .0625, .03125):
                fd = (field_features(z+h*dz, goal)-field_features(z-h*dz, goal))/(2*h)
                rows.append(dict(device=d, mesh=m, scenario=scenario, label=q["label"],
                                 scale=scale, h=h, **{"error_"+k: x for k, x in
                                 zip(("E", "theta", "gain", "b"), abs(fd-analytic), strict=True)}))
    return rows


def compare(dev, z, goal, true):
    G, C = split(z, goal)
    exact = np.array([float(true[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")]).reshape(2, 2)
    if (not np.isfinite([C, exact, G]).all() or min(np.linalg.det(C), np.linalg.det(exact)) <= 0
            or not np.isfinite([float(true[k]) for k in ("E", "J", "L", "F", "b")]).all()):
        raise ArithmeticError("Invalid field comparison")
    delta = np.linalg.norm(C-exact, 2)
    E, theta, gain, b = field_features(z, goal)
    J = np.linalg.norm(C-goal, 2)
    L = np.hypot(E, J)
    F = float(function(dev, E, np.degrees(theta), gain))
    de, dj, dl, df, db = [abs(x-float(true[k])) for x, k in
                          zip((E, J, L, F, b), ("E", "J", "L", "F", "b"), strict=True)]
    if dev.endswith("rot"):
        a = np.linalg.norm(polar(C)[0])
        ef = np.degrees(np.arcsin(delta/a)) if delta < a else 180.
    elif dev.endswith("conc"):
        s = np.linalg.svd(C, compute_uv=False)
        ef = max(np.sqrt(np.prod(s+delta))-gain, gain-np.sqrt(np.prod(np.maximum(0., s-delta))))
    else:
        ef = de
    el = np.hypot(de, delta)
    if max(dl-el, dj-delta, db-delta, df-ef) > 1.e-10:
        raise ArithmeticError("Observation envelope violation")
    return dict(E=E, J=J, L=L, F=F, b=b, err_E=de, err_J=dj, err_L=dl, err_F=df, err_b=db,
                bound_C=delta, bound_L=el, bound_F=ef)


def risk_table(dev, reports):
    def summarize(sign):
        x = np.array([[r[q]+sign*r[h] for r in reports]
                      for q, h in (("L", "bound_L"), ("F", "bound_F"), ("b", "bound_C"))])
        a, b, c = np.maximum(x, 0.)
        return reduce_cases(a, b, c if dev.endswith("rot") else None)
    lo, center, hi = [summarize(sign) for sign in (-1, 0, 1)]
    cap = reference(dev)[2]
    flag = lambda a: int(np.all(a[2] <= cap*(1.+TOL)))
    return dict(N=center[0], W=center[1], N_lower=lo[0], W_lower=lo[1], N_upper=hi[0], W_upper=hi[1],
                certain=flag(hi), possible=flag(lo), point=flag(center),
                ratio=np.max(center[2]/cap), bound_ratio=np.max(hi[2]/cap))


def build(folder=DATA):
    search = read(folder/"guard_search.csv")
    truth = read(folder/"guard_direct.csv")
    match = {(q["device"], q["tag"], int(q["mesh"]), q["scenario"]): q for q in truth}
    reports, envelope = [], []
    with np.load(folder/"guard_observations.npz", allow_pickle=False) as obs:
        fd = finite_difference(search, obs)
        for dev in PRIORITY:
            goal = obs[dev+"__goal"]
            for tag in (*SLOTS, "update"):
                trial, = [q for q in search if q["device"] == dev and q["slot"] == tag]
                for method in ("z", "legacy", "tangent"):
                    vals = obs[dev+"__"+trial["label"]+"__"+method]
                    head = dict(device=dev, tag=tag, method=method, label=trial["label"])
                    case = []
                    for z, (m, s) in zip(vals, CASES, strict=True):
                        actual = match[dev, tag, m, s]
                        if actual["key"] != trial["key"]:
                            raise ValueError("Wrong prediction pairing")
                        case.append(dict(**head, mesh=m, scenario=s, **compare(dev, z, goal, actual)))
                    reports.extend(case)
                    envelope.append(dict(**head, **risk_table(dev, case)))
    return reports, envelope, fd


if __name__ == "__main__":
    for name, table in zip(("errors", "envelope", "derivative"), build(), strict=True):
        write_table(DATA/f"guard_{name}.csv", table)
