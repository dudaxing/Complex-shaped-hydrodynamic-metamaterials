"""Independent conforming periodic P2/P1 Stokes check on regular Voronoi cells.

Unit cell area and viscosity are one. Straight polygonal wall segments converge
to the ellipse; no rasterization or symmetry reconstruction is used.
"""
import numpy as np
from scipy.sparse import coo_matrix, bmat
from scipy.sparse.linalg import splu


def mesh(n, fraction, s, theta, sides, layers, *, with_topology=False):
    """Radial rings, each quadrilateral split symmetrically into 4 triangles.

    The optional topology gives the wall vertices and connectivity needed
    to differentiate the triangle coordinates without changing any DOFs.
    """
    if n not in (4, 6) or min(sides, layers) < 2 or not 0 < fraction < 1:
        raise ValueError("require square or hexagon, positive area and a resolved mesh")
    count = sides * n
    inradius = 1 / np.sqrt(n * np.tan(np.pi/n))
    angles = (2*np.arange(n)-1)*np.pi/n
    corners = np.column_stack((np.cos(angles), np.sin(angles)))*inradius/np.cos(np.pi/n)
    f = np.arange(sides)[None, :, None]/sides
    xy = ((1-f)*corners[:, None] + f*np.roll(corners, -1, axis=0)[:, None]).reshape(-1, 2)
    r = np.sqrt(fraction / np.pi)
    axes = r*np.exp([s, -s])
    c, d = np.cos(theta), np.sin(theta)
    basis = np.array([[c, -d], [d, c]])
    if np.max(np.linalg.norm((np.column_stack((np.cos(angles+np.pi/n),
                                               np.sin(angles+np.pi/n))) @ basis)*axes,
                             axis=1)) >= inradius:
        raise ValueError("ellipse reaches a cell face")
    inner = xy / np.linalg.norm((xy @ basis) / axes, axis=1)[:, None]
    rings = np.linspace(inner, xy, layers+1).reshape(-1, 2)
    i = np.arange(layers*count)
    j = i + np.where((i+1) % count == 0, 1-count, 1)
    quad = np.column_stack((i, i+count, j+count, j))
    nodes = np.vstack((rings, rings[quad].mean(axis=1)))
    tri = np.stack([quad, np.roll(quad, -1, axis=1),
                    np.repeat((i+len(rings))[:, None], 4, axis=1)], axis=-1).reshape(-1, 3)
    # Edge midside DOFs, ordered as (01, 12, 20) after the three vertices.
    edges, idx = np.unique(np.sort(np.stack((tri, np.roll(tri, -1, axis=1)),
                                            axis=-1).reshape(-1, 2)), axis=0, return_inverse=True)
    p2 = np.column_stack((tri, idx.reshape(tri.shape)+len(nodes)))
    ids = np.arange(len(nodes)+len(edges))
    outer = layers*count
    outside = np.flatnonzero((edges[:, 0] >= outer) & (edges[:, 1] < outer+count))
    lookup = {tuple(edges[k]): k+len(nodes) for k in outside}
    # Opposite faces are translates, traversed in reverse. Identify both
    # endpoints (including transitive corner classes) and boundary midpoints.
    for face in range(n//2):
        a = outer + (face*sides + np.arange(sides+1)) % count
        b = outer + ((face+n//2+1)*sides - np.arange(sides+1)) % count
        for u, v in zip(a, b):
            if ids[u] != ids[v]:
                ids[ids == ids[v]] = ids[u]
        for u, v in zip(a[:-1], b[:-1]):
            ids[lookup[(u, u+1)]] = lookup[tuple(sorted((v, outer+(v-outer-1) % count)))]
    ids[:count] = -1
    ids[len(nodes)+np.flatnonzero(edges[:, 1] < count)] = -1
    _, p_id = np.unique(np.where(ids[:len(nodes)] < 0, np.arange(len(nodes)),
                                  ids[:len(nodes)]), return_inverse=True)
    _, v_id = np.unique(ids, return_inverse=True)
    result = nodes[tri], v_id[p2]-1, p_id[tri]
    if with_topology:
        return (*result, (inner, quad, tri))
    return result


def system(xyz, vel, pres):
    """Assemble the mixed Stokes matrix and both unit-force columns."""
    d = xyz[:, 1:] - xyz[:, :1]
    area = .5*np.linalg.det(d)
    if np.any(area <= 0):
        raise ValueError("folded triangle")
    grad = np.array([[-1., -1.], [1., 0.], [0., 1.]]) @ np.linalg.inv(d).transpose(0, 2, 1)
    stiff = np.zeros((len(area), 6, 6))
    div = np.zeros((len(area), 3, 6, 2))
    # Edge-midpoint rule integrates all products here (degree <= 2) exactly.
    for lam in ((.5, .5, 0.), (0., .5, .5), (.5, 0., .5)):
        l = np.array(lam)[None, :, None]
        g = np.concatenate(((4*l-1)*grad,
                            4*(l*np.roll(grad, -1, axis=1)+np.roll(l, -1, axis=1)*grad)), axis=1)
        stiff += (area/3)[:, None, None]*(g @ g.transpose(0, 2, 1))
        div -= (area/3)[:, None, None, None]*l[:, :, None, :]*g[:, None, :, :]
    return assemble_mixed(vel, pres, area, stiff, div)


def assemble_mixed(vel, pres, area, stiff, div):
    """Linear assembly for element matrices or their Taylor coefficients."""
    nv, npres = int(vel.max()+1), int(pres.max()+1)
    def assemble(row, mat, size):
        ii = np.broadcast_to(row[:, :, None], mat.shape)
        jj = np.broadcast_to(vel[:, None, :], mat.shape)
        mask = (ii >= 0) & (jj >= 0)
        return coo_matrix((mat[mask], (ii[mask], jj[mask])), shape=(size, nv)).tocsr()
    a = assemble(vel, stiff, nv)
    bx, by = (assemble(pres, div[:, :, :, k], npres)[1:] for k in range(2))
    saddle = bmat([[a, None, bx.T], [None, a, by.T], [bx, by, None]], format="csc")
    force = np.zeros((saddle.shape[0], 2))
    mid = vel[:, 3:].ravel()
    mask = mid >= 0
    force[:nv, 0] = np.bincount(mid[mask], np.repeat(area/3, 3)[mask], minlength=nv)
    force[nv:2*nv, 1] = force[:nv, 0]
    return saddle, force


def solve(n, fraction, s, theta, sides=12, layers=8):
    """Return permeability and diagnostics for one actual orientation in radians."""
    xyz, vel, pres = mesh(n, fraction, s, theta, sides, layers)
    saddle, force = system(xyz, vel, pres)
    # All velocity diagonals are positive. Use modest pivoting to avoid
    # spurious pressure fill, and report the residual of the original system.
    sol = splu(saddle, diag_pivot_thresh=0.01).solve(force)
    k = force.T @ sol
    residual = np.linalg.norm(saddle@sol-force)/np.linalg.norm(force)
    return (k+k.T)/2, dict(residual=float(residual), n_dof=len(sol),
                          reciprocity=float(np.linalg.norm(k-k.T)/np.linalg.norm(k)),
                          fluid_area=float(.5*np.linalg.det(xyz[:, 1:]-xyz[:, :1]).sum()))
