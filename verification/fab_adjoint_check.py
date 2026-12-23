"""Small heterogeneous R6 array. Check all seven outputs without using adjoint code as truth."""
import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

from . import fab_adjoint as adj
from . import port_operator as op
from .neighbor_fields import norms, observation
from .neighbor_schur import distances, assembled_distances, mac, _means
from .tol_response import DATA, write_table

N, M, R, D = 4, 12, 6, 2.05
GAPS = (0., .1)
SHAPES = ((0, .56, .56, 0.), (1, .60, .29, .43), (0, .48, .33, -.75),
          (1, .68, .42, -.61), (0, .36, .68, .11), (1, .59, .53, 1.11))
CUR = np.array([1, 0, 2, 4, 0, 1, 4, 0, 0, 5, 2, 3, 3, 1, 0, 0])
MOVES = np.array([[0, 3], [5, 4], [6, 1], [11, 2]])
STEPS = (1/16, 1/32, 1/64, 1/128, 1/256)
COMPONENTS = ("G00", "G01", "G11", "C00", "C01", "C10", "C11")
REPORT = DATA/"fab_adjoint.csv"


def setup():
    lib = [op.condense_tile(distances(shape, M), (0, 0, 0), M, R, 12/D**2)
           for shape in SHAPES]
    arrays = tuple(np.stack([block[j] for block in lib]) for j in range(3))
    outer = ~np.isin(np.arange(N*N), [5, 6, 9, 10])
    core = np.isin(np.arange(N*N), [5, 10])
    angle = np.pi/3
    target = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return arrays, (core, outer, target)


def mac_field(cur):
    tiles = [[SHAPES[i] for i in row] for row in cur.reshape(N, N)]
    sys = mac(assembled_distances(tiles, M), 1./M, False)
    A = sys.A+sparse.diags(12/D**2*sys.F.sum(axis=1))
    X = sparse.linalg.splu(A.tocsc()).solve(sys.F)
    return _means(sys.fields(X), M).reshape(-1, 2, 2)


def original(blocks):
    u, _ = op._global(list(zip(*blocks, strict=True)), N, R)
    return u.reshape(-1, 2, 2)


def tangent(blocks, deltas):
    """Full scatter of local matrices followed by one direct tangent solve."""
    ids, _, _, size = op._indices(N, R)

    def scatter(local):
        S, d, _ = local
        K = np.zeros((size, size))
        f = np.zeros((size, 2))
        for idx, A, F in zip(ids, S, d, strict=True):
            K[np.ix_(idx, idx)] += A
            f[idx] += F
        return K, f

    K, f = scatter(blocks)
    dK, df = scatter(deltas)
    lu = sparse.linalg.splu(sparse.csc_matrix(K))
    y = lu.solve(f)
    dy = lu.solve(df-dK@y)
    return deltas[2]+deltas[1].transpose(0, 2, 1)@y[ids]+blocks[1].transpose(0, 2, 1)@dy[ids]


def channel(u, g, du):
    """Solve the original four-by-four channel equations and their tangent."""
    if not g:
        return D*u, D*du
    eye, q = np.eye(2), 12/D**2
    A = np.block([[eye, q*g/D*eye], [q*u.mean(axis=0), 12/g**2*eye]])
    P, W = np.split(np.linalg.solve(A, np.vstack([eye, eye])), 2)
    rhs = np.vstack([np.zeros_like(eye), -q*du.mean(axis=0)@P])
    dP, dW = np.split(np.linalg.solve(A, rhs), 2)
    return D*u@P+g*W, D*(du@P+u@dP)+g*dW


def reference(u, du, b, gap, controls):
    core, outer, goal = controls
    U, dU = channel(u, gap, du)
    B = channel(b, gap, np.zeros_like(b))[0]
    obs = observation(U, B, core, outer)
    slope = observation(dU+B, B, core, outer)
    G = obs[:-2].T@obs[:-2]
    dG = obs[:-2].T@slope[:-2]
    dG = dG+dG.T
    return (np.r_[G[np.triu_indices(2)], (obs[-2:]-goal).ravel()],
            np.r_[dG[np.triu_indices(2)], (slope[-2:]-np.eye(2)).ravel()],
            norms(obs, goal)["L"]**2)


def perturbation(lib, moves):
    result = []
    pos, dst = moves.T
    for array in lib:
        v = np.zeros_like(array[CUR])
        v[pos] = array[dst]-array[CUR[pos]]
        result.append(v)
    return result


def study():
    lib, controls = setup()
    blocks = tuple(a[CUR] for a in lib)
    raw = original(blocks)
    bg = mac_field(np.zeros_like(CUR))
    scenarios = [(D, g, bg) for g in GAPS]
    offsets = {"raw": np.zeros_like(raw), "fixed": mac_field(CUR)-raw}
    groups = [(f"cell{m[0]}", [j]) for j, m in enumerate(MOVES)]
    groups.append(("joint", np.arange(len(MOVES))))
    rows = []
    adjoints = {name: adj.evaluate(lib, CUR, scenarios, controls, MOVES,
                                  off if name == "fixed" else None, N, R)
                for name, off in offsets.items()}
    for label, members in groups:
        delta = perturbation(lib, MOVES[members])
        du = tangent(blocks, delta)

        def shifted(step):
            return original(tuple(v+step*w for v, w in zip(blocks, delta, strict=True)))

        data = {s: shifted(s) for e in STEPS for s in (-e, e)}
        final = shifted(1.)
        for name, off in offsets.items():
            pred, values, gradients, residual = adjoints[name]
            for i, gap in enumerate(GAPS):
                a, exact, base = reference(raw+off, du, bg, gap, controls)
                derivative = gradients[i, members].sum(axis=0)
                end, _, full = reference(final+off, du, bg, gap, controls)
                estimate = float(adj.loss2(a+derivative))
                for h in STEPS:
                    plus, minus = [reference(data[s]+off, du, bg, gap, controls)[0] for s in (h, -h)]
                    fd = (plus-minus)/(2*h)
                    row = dict(direction=label, correction=name, gap_um=round(gap*800), step=h,
                               offset_norm=np.linalg.norm(off), residual=residual,
                               raw_max=np.abs(pred-raw).max(), obs_max=np.abs(a-values[i]).max(),
                               loss2_err=abs(adj.loss2(values[i])-base),
                               tangent_max=np.abs(exact-derivative).max(),
                               fd_rel=np.linalg.norm(fd-derivative)/np.linalg.norm(derivative),
                               replace_obs_rel=np.linalg.norm(end-a-derivative)/np.linalg.norm(end-a),
                               loss2_base=base, loss2_prediction=estimate, loss2_full=full)
                    for k, c in enumerate(COMPONENTS):
                        row[c+"_adjoint"] = derivative[k]
                        row[c+"_tangent"] = exact[k]
                        row[c+"_fd"] = fd[k]
                    rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    results = study()
    write_table(args.output, results)
    for k in ("residual", "raw_max", "obs_max", "loss2_err", "tangent_max", "replace_obs_rel"):
        print(k, max(x[k] for x in results))
