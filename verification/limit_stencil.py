"""Geometry-only comparison of V6, the one-step extension and port tiles.

No Stokes system is solved. Distances are in pitches unless used by the
physical MAC cut-fraction routine, for which they are converted back to mm.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np

from reproduction.em_solver import _cutcell_alpha
from .grid_geometry import active
from . import limit_wall as lw
from . import port_operator as op
from .study_lattice_mfdco import DATA, REV, archived_workflow, dump


OUTPUT = DATA/"limit_stencil.json"
MESHES = (20, 25, 30, 35)
PITCH = .08
CHECK = 1.e-10


def layouts():
    """A background ring keeps artificial open edges away from all cuts."""
    with np.load(DATA/"grid_geometry.npz", allow_pickle=False) as ar:
        sid, p = ar["FA_sid"], ar["FA_p"]
    k, q = lw.uniform(n=5)
    use = [(0, 0), (9, 34), (17, 16), (10, 33), (9, 29), (9, 31)]
    for t, pos in enumerate(use):
        loc = (1+t//3, 1+t % 3)
        if int(sid[pos]) != t:
            raise ValueError("unknown frozen pillar")
        k[loc], q[loc] = sid[pos], p[pos]
    yield "mixed", k, q
    k, q = lw.uniform(n=5)
    k[1:4, 1:4] = sid[23:26, 15:18]
    q[1:4, 1:4] = p[23:26, 15:18]
    yield "cloak", k, q
    # Both margins exceed h/2 at m>=20, yet the gap is shorter than 2h.
    k, q = lw.uniform(n=4)
    q[1, 1, 0], q[2, 1, 0] = .948, .926
    yield "narrow", k, q


def cut_links(sdf, masks, offset=(0, 0), scale=PITCH, local=False):
    """Keys identify the active endpoint and its oriented, same-velocity neighbour."""
    links = {}
    for comp, (phi, a) in enumerate(zip(sdf[1:], masks[1:], strict=True)):
        for axis in (0, 1):
            for step in (-1, 1):
                use = a & ~np.roll(a, -step, axis)
                np.moveaxis(use, axis, 0)[-1 if step == 1 else 0] = False
                i, j = np.where(use)
                if local:
                    # Tangential links on a shared normal face would have
                    # half weight in the tile matrix. All such faces are open.
                    if axis != comp and np.any(np.isin((i, j)[comp], [0, a.shape[comp]-1])):
                        raise ArithmeticError("blocked tile seam")
                elif np.any(np.isin((i, j)[comp], [0, a.shape[comp]-1])):
                    raise ArithmeticError("wall reaches an external boundary equation")
                d0 = phi[i, j]
                d1 = phi[i+step*(axis == 0), j+step*(axis == 1)]
                alpha = _cutcell_alpha(d0*scale, d1*scale, .05)
                links.update({(comp, axis, step, int(x), int(y)): float(v)
                              for x, y, v in zip(i+offset[0], j+offset[1], alpha, strict=True)})
    return links


def reference(cap, sid, params, m):
    """Nine neighbouring pillars, physical coordinates, *then* snap to zero."""
    dx, *dist = cap.build_assembled_tomas_sdf(sid, params, M_cell=m, L_dom=len(sid)*PITCH)
    np.testing.assert_allclose(dx, PITCH/m, atol=1.e-16)
    return tuple(np.where(abs(z) <= lw.TOL*PITCH, 0., z/PITCH) for z in dist)


def stitch(wall, sid, params, m):
    """Compare local stencils without minimising distances on shared faces.

    Normal links arriving at a seam use the local side's own distance. The
    port formulation does not replace it with its neighbour's distance.
    """
    n, width = len(sid), len(sid)*m
    merged = [np.full(shape, -1, np.int8) for shape in
              ((width, width), (width+1, width), (width, width+1))]
    links, edits, cache = {}, [], {}
    for i, j in np.ndindex(n, n):
        kind, p = int(sid[i, j]), params[i, j]
        key = (kind, p.tobytes())
        if key not in cache:
            d, diag = op.distances(wall, kind, p, m)
            # Use the production tile assembly to read the actual face IDs.
            sys = op.mac(d, 1./m, False)
            masks = (sys.pressure >= 0, *(f >= 0 for f in sys.faces))
            for z in masks:
                if not (z[[0, -1]].all() and z[:, [0, -1]].all()):
                    raise ArithmeticError("an inactive strip breaks trace compatibility")
            cache[key] = d, diag, masks
        d, diag, masks = cache[key]
        if any(diag):
            edits.append(dict(tile=[i, j], pressure=diag[0], velocity=diag[1], sealed=diag[2]))
        for a, b in zip(merged, masks, strict=True):
            view = a[i*m:i*m+b.shape[0], j*m:j*m+b.shape[1]]
            if np.any((view >= 0) & (view != b)):
                raise ArithmeticError("inconsistent face activity")
            view[:] = b
        cuts = cut_links(d, masks, (i*m, j*m), scale=1., local=True)
        if links.keys() & cuts.keys():
            raise ArithmeticError("multiple assignments to a directed wall link")
        links.update(cuts)
    if any(np.any(a < 0) for a in merged):
        raise ArithmeticError("unassigned point")
    return tuple(a.astype(bool) for a in merged), links, edits


def compare(a, links_a, b, links_b):
    diff = [int((x != y).sum()) for x, y in zip(a, b, strict=True)]
    common = sorted(links_a.keys() & links_b.keys())
    x = np.array([links_a[k] for k in common])
    y = np.array([links_b[k] for k in common])
    d = abs(x-y)
    extra = len(links_b)-len(common)
    missing = len(links_a)-len(common)
    example = None
    if d.max(initial=0.) > CHECK:
        j = int(d.argmax())
        example = dict(link=list(common[j]), a=x[j], b=y[j])
    return dict(mask_diff=diff, common=len(common), added=extra, removed=missing,
                alpha_changed=int((d > CHECK).sum()), alpha_max=float(d.max(initial=0.)),
                inverse_max=float(abs(1./x-1./y).max(initial=0.)),
                relative_penalty_max=float(abs(x/y-1).max(initial=0.)),
                fixed_space=not any(diff) and extra == missing == 0,
                example=example)


def check(wall, cap, sid, params, m):
    full = reference(cap, sid, params, m)
    ext = lw.assemble(wall, sid, params, m)
    a, b = (active(*(z > 0 for z in sdf)) for sdf in (full, ext))
    x, y = cut_links(full, a), cut_links(ext, b)
    ports, local, edits = stitch(wall, sid, params, m)
    return dict(m=m, dimensions=[int(z.sum()) for z in a], cuts=len(x),
                raw_sign_diff=[int(((r > 0) != (s > 0)).sum()) for r, s in zip(full, ext)],
                max_distance_diff=[float(abs(r-s).max()) for r, s in zip(full, ext)],
                full_vs_extension=compare(a, x, b, y),
                extension_vs_port=compare(b, y, ports, local), port_edits=edits)


def main():
    cases = {}
    with TemporaryDirectory() as tmp:
        micro, _, cap = archived_workflow(Path(tmp))
        wall = lw.Wall(micro)
        for key, sid, params in layouts():
            rows = cases[key] = []
            for m in MESHES:
                z = check(wall, cap, sid, params, m)
                rows.append(z)
                print(key, m, z["full_vs_extension"], z["extension_vs_port"], flush=True)
    dump(OUTPUT, dict(revision=REV, tol=lw.TOL, threshold=CHECK, pitch_mm=PITCH, cases=cases))


if __name__ == "__main__":
    main()
