"""Two-layout secant transport of the normalized core and exterior Gram.

All fixed calibration states come from 5202573. No evaluation of a new layout
or new resolution is used to form either the anchors or the beam objective.
"""
import math
from pathlib import Path
import numpy as np
from reproduction import geometry
from .neighbor_fields import masks, observation
from .conc_batch import label

DEVICES = ("comp_conc", "circ_conc")
GOALS = dict(comp_conc=math.exp(.5), circ_conc=1.5)
STATES = [(m, s) for m in (10, 12, 16, 20, 30)
          for s in (["N", "S", "R", "s", "r"] if m == 10 else
                    ["N", "S", "R"] if m <= 16 else ["N"])]
DEPTH = dict(N=(1600, 0), S=(1600, 160), R=(1760, 160),
             s=(1600, 80), r=(1680, 80))
ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"/"gap2"
BUDGET = 16


def feature(d, x, blank):
    core, _, ext = masks(geometry, d)
    z = observation(x, blank, core, ext)
    a = z[:-2].T @ z[:-2]
    return np.r_[a[0, 0], a[0, 1], a[1, 1], z[-2:].ravel()]


def metrics(z, d):
    xx, xy, yy, a, b, c, e = np.moveaxis(z, -1, 0)
    det = a*e-b*c
    if np.any(det <= 0) or not np.isfinite(z).all():
        raise ValueError("invalid transfer")
    gain = np.sqrt(det)
    anti = .5*np.hypot(a-e, b+c)
    J = np.hypot(.5*(a+e)-GOALS[d], .5*(c-b))+anti
    E = np.sqrt(np.maximum(0., .5*(xx+yy+np.hypot(xx-yy, 2*xy))))
    return dict(G=gain, F=abs(gain-GOALS[d]), b=anti, E=E, J=J, L=np.hypot(J, E))


def train(bank, d):
    def extract(m, key, z, v):
        t, g = DEPTH[key]
        return feature(d, bank[label(d, v, m, t, g, z)],
                       bank[label("uniform", "bg", m, t, g, z)])
    return np.array([[extract(m, k, z, v) for v in ("cad", "fab")]
                     for m, k, z in [(30, "N", 0)]+[(m, k, 1) for m, k in STATES]])


def prepare(dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    with np.load(ROOT/"data"/"conc3d"/"fields.npz", allow_pickle=False) as f:
        for d in DEVICES:
            np.savez_compressed(dest/f"train_{d}.npz", anchors=train(f, d),
                                cad=f[label(d, "cad", 30, 1600, 0, 0)],
                                bg=f[label("uniform", "bg", 30, 1600, 0, 0)])


def secant(dx, dy, prior):
    """Minimum Frobenius change from a scalar map carrying dx to dy."""
    denom = dx@dx
    if denom <= 1.e-20:
        raise ArithmeticError("unidentifiable secant")
    return prior*np.eye(len(dx))+np.outer(dy-prior*dx, dx)/denom


class Transfer:
    def __init__(self, d, anchors, mode="secant"):
        if d not in DEVICES or anchors.shape != (len(STATES)+1, 2, 7):
            raise ValueError("wrong calibration")
        self.device = d
        self.base = anchors[0, 0]
        self.fixed = anchors[1:, 0, :]
        self.operators = np.zeros((len(STATES), 7, 7))
        x = anchors[0, 1]-self.base
        for j, (m, s) in enumerate(STATES):
            y = anchors[j+1, 1]-self.fixed[j]
            nominal = self.fixed[STATES.index((m, "N"))]
            # Uniform background is a fixed point in the core. Channel
            # shrinkage is inferred at fixed mesh and geometry.
            g0 = metrics(nominal, d)
            g = metrics(self.fixed[j], d)
            scales = ((g["E"]/g0["E"])**2, (g["G"]-1)/(g0["G"]-1))
            for part, scale in zip((slice(3), slice(3, 7)), scales, strict=True):
                if mode == "secant":
                    op = secant(x[part], y[part], scale)
                elif mode in ("identity", "scale"):
                    op = np.eye(len(x[part]))*(1. if mode == "identity" else scale)
                else:
                    raise ValueError(mode)
                self.operators[j, part, part] = op

    def predict(self, features, states=STATES):
        idx = [STATES.index(q) for q in states]
        return self.fixed[idx]+np.einsum("sij,...j->...si", self.operators[idx],
                                         np.asarray(features)-self.base)

    def objective(self, d, center, trial, arm):
        if d != self.device or not np.allclose(center, self.base, atol=1e-11, rtol=1.e-9):
            raise ValueError("incorrect R6 calibration")
        if arm == 0:
            # Matched uncorrected nominal ablation. Includes both tensor modes.
            a = metrics(trial, d)
            return a["F"]+a["b"]+.25*a["E"]
        idx = [(30, "N"), (20, "N"), (16, "N"), (16, "S"), (16, "R")]
        def obj(x):
            y = metrics(self.predict(x, idx), d)
            g, b = y["G"], y["b"]
            return np.stack([y["F"][..., 0], y["F"][..., 1],
                             g[..., 2]-g[..., 3], g[..., 2]-g[..., 4],
                             b[..., 0], b[..., 3], b[..., 4],
                             np.max(y["E"], axis=-1), y["L"][..., 3]], axis=-1)
        diff = obj(trial)-obj(center)
        # Loss increments are much smaller than changes in gain itself.
        weights = {1: [1., .35, 1., 1., .5, .25, .25, .3, .7],
                   2: [.2, .2, 10., 4., .2, 1., .4, .6, .15],
                   3: [.25, .2, 4., 2., 1., 1.5, .7, .8, .25]}
        # Absolute increments, not ratios to a near-zero b or F.
        caps = np.array([.0005, .0005, .00012, .00012, .0003, .00025, .00025, .0003, .0005])
        return diff@weights[arm]+12.*np.maximum(diff-caps, 0.).sum(axis=-1)


def search(root, d):
    import json
    from time import perf_counter
    from .gap_r6 import generate
    root = Path(root)
    f = root/"results"/f"beam_{d}.npz"
    if f.exists():
        raise FileExistsError(f)
    with np.load(root/f"train_{d}.npz", allow_pickle=False) as t:
        model = Transfer(d, t["anchors"])
        start = perf_counter()
        layouts, fields, ledger = generate(root/"library", d, mesh=30, budget=BUDGET,
                                          score=model.objective, anchor=(t["cad"], t["bg"]))
    bank = {}
    for tag, (sid, params) in layouts.items():
        bank[tag+"_sid"], bank[tag+"_params"], bank[tag+"_field"] = sid, params, fields[tag]
    np.savez_compressed(f, **bank, ledger=json.dumps(ledger, default=lambda v: v.item()),
                        seconds=perf_counter()-start)
    print("generated", f, flush=True)
