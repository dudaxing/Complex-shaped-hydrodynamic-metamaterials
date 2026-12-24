"""Independent one-period square controls. Never solve a full device here."""
import numpy as np
from scipy.sparse import diags
from .bridge_gain_fields import process, op, MESHES
from .neighbor_schur import mac, _solve

SAMPLE = (28, 29, 30, 31, 32, 39, 40, 41, 50, 60, 70, 80, 100, 120)


def rounded_square(m, mask):
    """Analytic SDF for outward-offset and then opened square, in pitch units."""
    offset, shrink, opening, _ = process(mask)
    radius = max(offset, opening)
    width = 224*(1.-shrink)+offset-radius
    x, y, _ = op._coordinates(m)
    dx, dy = abs(x)*800-width, abs(y)*800-width
    d = (np.hypot(np.maximum(dx, 0.), np.maximum(dy, 0.))+np.minimum(np.maximum(dx, dy), 0.)-radius)/800.
    d[abs(d) < 1.e-12] = 0.
    pp, u, v = np.split(d, [m*m, 2*m*m+m])
    return pp.reshape(m, m), u.reshape(m+1, m), v.reshape(m, m+1)


def local(m, pressure, walls):
    phi = rounded_square(m, pressure)[0]
    faces = rounded_square(m, walls)[1:]
    system = mac((phi, *faces), 1./m, True)
    A = (system.A+diags(3.*system.F.sum(axis=1))).tocsc()
    y = _solve(A, system.F, len(system.F)-1)
    residual = np.linalg.norm(A@y-system.F)/np.linalg.norm(system.F)
    tensor = system.F.T@y
    k = np.trace(tensor)/2.
    dev = np.linalg.norm(tensor-k*np.eye(2))/k
    if not (residual < 1.e-8 and k > 0 and dev < 1.e-9):
        raise ArithmeticError((m, pressure, walls, k, dev, residual))
    return dict(mesh=m, pressure=pressure, faces=walls, p_fluid=np.count_nonzero(phi > 0),
                active=sum(np.count_nonzero(x >= 0) for x in system.faces),
                k=k, residual=residual, isotropy=dev)


def sweep():
    rows = []
    for m in SAMPLE:
        combinations = [(i, i) for i in (1, 3, 5, 7)]
        if m in MESHES:
            combinations += [(1, 5), (5, 1)]
        base = local(m, *combinations[0])
        for p, w in combinations:
            row = base if (p, w) == (1, 1) else local(m, p, w)
            rows.append(dict(**row, rel_change=(row["k"]-base["k"])/base["k"]))
    return rows
