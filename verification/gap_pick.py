"""Promotion depends only on the 5202573 controls, R6 beam and M10 N/S screens."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import conc_ledger
from .gap_model import DEVICES, Transfer, train, feature, metrics, ROOT
from .gap_jobs import beam, shortlist, job, label

SCREEN = [(10, "N"), (10, "S")]
TEST = [(30, "N"), (16, "N"), (16, "S"), (16, "R")]
CAP = dict(F=.0005, b=.0003, E=.0003, L=.0005, D=.00012)


def read_mac(path, j, key):
    r, u, p = conc_ledger._fresh(path, j)
    with patch.dict(conc_ledger.KEYS, {j[:2]: key}):
        conc_ledger.admit(j, r, u, p)
    return r, u if j[-1] else u*(j[3]/800.)


def corrected(d, rows, bank, v):
    # Re-evaluate on the reference field, not by adding nonlinear metrics.
    blank = bank[label(*job("uniform", "bg", 30, "N", 0))]
    anchor = bank[label(*job(d, "cad", 30, "N", 0))]
    x = anchor+(rows[v][2]-rows["cad"][2])
    z = feature(d, x, blank)
    np.testing.assert_allclose(z, rows[v][0]["actual"], atol=1.e-12, rtol=1.e-10)
    return z


def deltas(z, ref, d):
    """N10, S10, N30, N16, S16, R16. Only two first states are observed."""
    def losses(q):
        m = metrics(q, d)
        g = m["G"]
        m["D"] = g[[0, 3, 3]]-g[[1, 4, 5]]
        return m
    a, b = losses(z), losses(ref)
    return {k: max(a[k]-b[k]) for k in CAP}


def rank(delta):
    penalty = sum(max(v/CAP[k]-1., 0.) for k, v in delta.items())
    # Both independent objectives carry one unit per tolerance. A tie uses tag.
    score = sum(delta[k]/CAP[k]*(1 if k in ("D", "b") else .25) for k in CAP)
    return float(penalty), float(score)


def pick(root, d, bank):
    root = Path(root)
    rows = beam(root, d)
    tr = Transfer(d, train(bank, d))
    base = tr.predict(tr.base, SCREEN+TEST)
    candidates = []
    for v in shortlist(rows):
        key = rows[v][0]["key"]
        obs = []
        for m, s in SCREEN:
            j = job(d, v, m, s)
            _, a = read_mac(root/(label(*j)+".npz"), j, key)
            obs.append(feature(d, a, bank[label(*job("uniform", "bg", m, s))]))
        z = corrected(d, rows, bank, v)
        diff = deltas(np.vstack((obs, tr.predict(z, TEST))), base, d)
        penalty, score = rank(diff)
        candidates.append(dict(device=d, tag=v, key=key, **diff, violation=penalty,
                               score=score, screen_ok=penalty == 0))
    winner = min(candidates, key=lambda r: (r["violation"], r["score"], r["tag"]))
    for row in candidates:
        row["advanced"] = row is winner
        row["pareto"] = not any(all(t[k] <= row[k] for k in CAP) and
                                any(t[k] < row[k] for k in CAP) for t in candidates)
    return winner["tag"], candidates


def promote(root, devices=DEVICES):
    with np.load(ROOT/"data"/"conc3d"/"fields.npz", allow_pickle=False) as f:
        return {d: pick(root, d, f) for d in devices}
