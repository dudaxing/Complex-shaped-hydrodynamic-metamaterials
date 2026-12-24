"""Check the virtual-gain penalty against signed R6 perturbations and realized MAC fields."""
import numpy as np
from .coop_model import DATA, ARMS, MESHES, constants, read, polar
from .coop_probe import STEPS
from .balance_model import write_table
from .guard_error import split

DEV = "comp_conc"
GOAL = np.eye(2)*np.exp(.5)


def cost(E, b, theta, plus, short, j):
    base, _, _, _, _, joint = constants(DEV)
    shift = max(0., joint[j]-short)
    u = np.hypot(plus+shift, b)*np.exp(1j*theta)
    return np.hypot(E, abs(u-GOAL[0, 0])+b)/base[6*j+4]


def derivative(plus, dp, short, ds, j):
    A, C = split(plus, GOAL)
    H, dC = split(dp, np.zeros_like(GOAL))
    B = split(short, GOAL)[1]
    dB = ds[3:].reshape(2, 2)
    gain, gs = np.sqrt(np.linalg.det(C)), np.sqrt(np.linalg.det(B))
    dg = gain*np.trace(np.linalg.solve(C, dC))*.5
    dgs = gs*np.trace(np.linalg.solve(B, dB))*.5
    _, _, _, _, _, joint = constants(DEV)
    if not gs < joint[j]:
        raise ValueError("The signed test requires the active shortfall branch")
    def axes(c):
        x, y, w, z = c.ravel()
        return .5*complex(x+z, w-y), .5*complex(x-z, w+y)
    u, v = axes(C)
    du, dv = axes(dC)
    b, theta = abs(v), np.angle(u)
    db, dt = (v.conjugate()*dv).real/b, (du/u).imag
    k, dk = gain+joint[j]-gs, dg-dgs
    a = np.hypot(k, b)
    da = (k*dk+b*db)/a
    w = a*np.exp(1j*theta)
    dw = np.exp(1j*theta)*(da+1j*a*dt)
    h = w-GOAL[0, 0]
    J = abs(h)+b
    dJ = (h.conjugate()*dw).real/abs(h)+db
    eig, V = np.linalg.eigh(A)
    if min(eig[-1]-eig[0], eig[-1], b, abs(h)) <= 1.e-14:
        raise ValueError("Non-smooth diagnostic")
    scale = constants(DEV)[0][6*j+4]
    T = np.sqrt(eig[-1]+J*J)/scale
    dT = (.5*V[:, 1]@H@V[:, 1]+J*dJ)/(T*scale**2)
    return T, dT


def virtual(p, s, j):
    return cost(*polar(p, GOAL), polar(s, GOAL)[3], j)


def differences(path=DATA):
    out = []
    with np.load(path/"coop_probe.npz") as z:
        for a in ARMS:
            for j, m in enumerate(MESHES):
                p, s = [f"{DEV}__{a}__{w}__M{m}__" for w in ("plus5", "nominal")]
                T, dT = derivative(z[p+"z"][0], z[p+"dz"][0], z[s+"z"][1], z[s+"dz"][1], j)
                if abs(T-virtual(z[p+"z"][0], z[s+"z"][1], j)) > 1.e-12:
                    raise ValueError("Inconsistent virtual cost")
                for i, h in enumerate(STEPS):
                    x, y = (z[key+"corners"+str(i)] for key in (p, s))
                    hi, lo = (virtual(x[k, 0], y[k, 1], j) for k in (0, 1))
                    fd = (hi-lo)/(2*h)
                    out.append(dict(device=DEV, arm=a, mesh=m, step=h, T=T, dT=dT,
                                    positive=hi, negative=lo, fd=fd, error=abs(fd-dT)))
    return out


def estimates(path=DATA):
    rows = {(r["arm"], r["tag"], int(r["mesh"]), r["scenario"]): r for r in
            read(path/"coop_direct.csv") if r["device"] == DEV}
    out = []
    with np.load(path/"coop_observations.npz") as z:
        for r in read(path/"coop_search.csv"):
            if not r["slot"] or r["device"] != DEV:
                continue
            a, t = r["arm"], r["slot"]
            for j, m in enumerate(MESHES):
                plus, short = (rows[a, t, m, s] for s in ("plus5", "short160"))
                x = {k: float(plus[k]) for k in ("E", "b", "angle_deg", "gain")}
                exact = cost(x["E"], x["b"], np.deg2rad(x["angle_deg"]), x["gain"], float(short["gain"]), j)
                for col in ("z", "tangent", "legacy"):
                    state = z[f'{DEV}__{a}_{r["label"]}__{col}']
                    v = virtual(state[6*j+4], state[6*j+1], j)
                    out.append(dict(device=DEV, arm=a, tag=t, mesh=m, key=r["key"], method=col, **x,
                                    short_gain=float(short["gain"]), T=exact, predicted=v, error=abs(v-exact)))
    return out


if __name__ == "__main__":
    write_table(DATA/"coop_virtual_fd.csv", differences())
    write_table(DATA/"coop_virtual_prediction.csv", estimates())
