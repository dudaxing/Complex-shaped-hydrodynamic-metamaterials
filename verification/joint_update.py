"""Finite joint R6 swaps using a selected inverse. Independent of the design search."""
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.linalg import block_diag
from .fab_adjoint import assemble
from .fab_adjoint_check import (N, R, M, CUR, MOVES, GAPS, setup, perturbation, original,
                                mac_field, reference)
from .tol_response import DATA, write_table


class GroupResponse:
    """Build A^{-1}P^T once for a prescribed union of possibly overlapping traces."""

    def __init__(self, blocks, sites, n=N, r=R):
        self.sites = tuple(map(int, sites))
        if len(set(self.sites)) != len(self.sites) or not self.sites or not all(0 <= x < n*n for x in sites):
            raise ValueError("Supply distinct grid sites")
        ids, upper, rhs = assemble(*blocks[:2], n, r)
        full = upper+upper.T-sparse.diags(upper.diagonal())
        lu = sparse.linalg.splu(full.tocsc())
        k = ids[list(self.sites)].ravel()
        coords, inverse = np.unique(k, return_inverse=True)
        probe = np.zeros((len(rhs), len(coords)))
        probe[coords, np.arange(len(coords))] = 1.
        self.y = lu.solve(rhs)
        self.Z = lu.solve(probe)[:, inverse.ravel()]
        self.ids = ids
        self.H = self.Z[k]
        self.k = k
        self.blocks = blocks
        self.base = self.field(self.y, blocks[1], blocks[2])
        self.prior_width = len(coords)

    def field(self, y, d, b):
        return b+d.transpose(0, 2, 1)@y[self.ids]

    def value(self, delta):
        ds, dd, db = delta
        off = np.ones(len(ds), bool)
        off[list(self.sites)] = False
        if any(np.any(a[off]) for a in delta):
            raise ValueError("Increment outside trace union")
        J = block_diag(*ds[list(self.sites)])
        f = dd[list(self.sites)].reshape(len(J), 2)
        source = f-J@self.y[self.k]
        matrix = np.eye(len(J))+J@self.H
        g = np.linalg.solve(matrix, source)
        residual = np.linalg.norm(matrix@g-source)/max(np.linalg.norm(source), 1.e-15)
        y = self.y+self.Z@g
        return self.field(y, self.blocks[1]+dd, self.blocks[2]+db), residual

    def mixed(self, a, b):
        def single(delta):
            J = block_diag(*delta[0][list(self.sites)])
            u = delta[1][list(self.sites)].reshape(len(J), 2)
            return J, self.Z@(u-J@self.y[self.k])
        A, ya = single(a)
        B, yb = single(b)
        yab = -self.Z@(A@yb[self.k]+B@ya[self.k])
        return (self.blocks[1].transpose(0, 2, 1)@yab[self.ids]
                +a[1].transpose(0, 2, 1)@yb[self.ids]+b[1].transpose(0, 2, 1)@ya[self.ids])


def experiment():
    lib, controls = setup()
    blocks = tuple(x[CUR] for x in lib)
    op = GroupResponse(blocks, MOVES[:, 0])
    raw = original(blocks)
    offset = mac_field(CUR)-raw
    bg = mac_field(np.zeros_like(CUR))
    fields, rows, mixed = {}, [], []
    for size in range(1, len(MOVES)+1):
        for combo in combinations(range(len(MOVES)), size):
            moves = MOVES[list(combo)]
            delta = perturbation(lib, moves)
            u, res = op.value(delta)
            truth = original(tuple(x+y for x, y in zip(blocks, delta, strict=True)))
            fields[combo] = truth
            direct_error = np.max(abs(u-truth))
            linear = raw+sum(fields[j,]-raw for j in combo)
            label = "-".join(map(str, moves[:, 0]))
            for gap in GAPS:
                def risk(w):
                    return np.sqrt(reference(w+offset, np.zeros_like(w), bg, gap, controls)[2])
                base = risk(raw)
                joint = risk(truth)
                rows.append(dict(sites=label, count=size, mesh=M, r=R, gap_um=int(800*gap),
                                 unique_columns=op.prior_width, repeated_size=len(op.k), residual=res,
                                 field_max=direct_error, additive_field_relative=np.linalg.norm(linear-truth)
                                 /np.linalg.norm(truth-raw), initial=base, exact=joint, reduced=risk(u),
                                 additive_field_loss=risk(linear),
                                 additive_loss=base+sum(risk(fields[j,])-base for j in combo)))
            if size == 2:
                a, b = (perturbation(lib, MOVES[[j]]) for j in combo)
                exact = op.mixed(a, b)
                for h in (1/64, 1/128, 1/256, 1/512):
                    def f(s, t):
                        return original(tuple(x+h*(s*i+t*j) for x, i, j in zip(blocks, a, b, strict=True)))
                    fd = (f(1, 1)-f(1, -1)-f(-1, 1)+f(-1, -1))/(4*h*h)
                    mixed.append(dict(sites=label, step=h, magnitude=np.linalg.norm(exact),
                                      error=np.linalg.norm(exact-fd)/np.linalg.norm(exact)))
    return rows, mixed


if __name__ == "__main__":
    r, m = experiment()
    write_table(DATA/"joint_updates.csv", r)
    write_table(DATA/"joint_mixed.csv", m)
    print(len(r), max(q["field_max"] for q in r), max(q["residual"] for q in r),
          max(q["additive_field_relative"] for q in r))
    for q in m:
        print(q["sites"], q["step"], q["magnitude"], q["error"])
