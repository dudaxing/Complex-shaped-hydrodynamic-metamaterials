"""Symmetry constrained angular prediction for mirror-symmetric Stokes cells.

Angles in this module are radians. All tensors are (..., 2, 2) and use a
single common positive reference permeability. Components are stored as
(m, u, v) where log K = [[m+u, v], [v, m-u]] in the stated coordinate frame.
"""
import numpy as np


def matrices(a, b, c):
    a, b, c = np.broadcast_arrays(a, b, c)
    return np.stack([a, b, b, c], axis=-1).reshape(a.shape + (2, 2))


def _turn(z, phi):
    m, u, v = np.moveaxis(z, -1, 0)
    c, s = np.cos(2*phi), np.sin(2*phi)
    return np.stack(np.broadcast_arrays(m, c*u-s*v, s*u+c*v), axis=-1)


def coordinates(k, theta=0.):
    """Components of R(theta)^T log K R(theta), also at repeated eigenvalues."""
    k = np.asarray(k, float)
    if k.shape[-2:] != (2, 2) or not np.all(np.isfinite(k)) or not np.allclose(
            k, k.swapaxes(-1, -2), atol=1e-14, rtol=1e-11):
        raise ValueError("expected real symmetric 2x2 matrices")
    eigen, vec = np.linalg.eigh(k)
    if np.any(eigen <= 0):
        raise ValueError("nonpositive permeability")
    logk = (vec*np.log(eigen)[..., None, :]) @ vec.swapaxes(-1, -2)
    a, c = logk[..., 0, 0], logk[..., 1, 1]
    z = np.stack([.5*(a+c), .5*(a-c), logk[..., 0, 1]], axis=-1)
    return _turn(z, -np.asarray(theta))


def permeability(z, theta=0.):
    m, u, v = np.moveaxis(_turn(z, np.asarray(theta)), -1, 0)
    x = np.hypot(u, v)
    a = np.cosh(x)
    b = np.divide(np.sinh(x), x, out=np.ones_like(x), where=x != 0)
    return np.exp(m)[..., None, None] * matrices(a+b*u, b*v, a-b*u)


def distance(a, b):
    """Affine-invariant SPD distance via generalized eigenvalues."""
    root = np.linalg.cholesky(a)
    x = np.linalg.solve(root, b)
    y = np.linalg.solve(root, x.swapaxes(-1, -2))
    ev = np.linalg.eigvalsh(.5*(y+y.swapaxes(-1, -2)))
    if np.any(ev <= 0):
        raise ValueError("nonpositive generalized eigenvalue")
    return np.linalg.norm(np.log(ev), axis=-1)


def predict(anchors, theta, n=4, middle=None):
    """Use measured K at 0, middle, pi/n. Return four predictions for each angle.

    anchors has shape (..., 3, 2, 2). theta is a 1D array. The two-endpoint
    estimate and the rigid baseline do not inspect the interior value.
    Only for shapes mirrored across the 0-degree axis, on a D_n lattice.
    The linear control interpolates co-rotated logarithms on the same anchors.
    """
    if n not in (4, 6):
        raise ValueError("use n=4 or 6")
    center = np.pi/(2*n) if middle is None else float(middle)
    alpha = n*center
    if not 0. < alpha < np.pi:
        raise ValueError("interior calibration angle required")
    theta = np.atleast_1d(np.asarray(theta, float))
    if theta.ndim != 1 or not np.all(np.isfinite(theta)):
        raise ValueError("expected an angle vector")
    vals = coordinates(anchors, np.array([0., center, np.pi/n]))
    if vals.shape[-2:] != (3, 3):
        raise ValueError("expected three calibration tensors")
    left, mid, right = (vals[..., j:j+1, :] for j in range(3))
    # Project away parity-forbidden endpoint terms in numerical data.
    left[..., 2] = 0
    right[..., 2] = 0
    t = n*theta
    x, y = np.cos(t), np.sin(t)
    avg, diff = (left+right)/2, (left-right)/2
    ends = avg + diff*x[:, None]
    ends[..., 2] = -diff[..., 1]*y
    z = avg + diff*x[:, None] + (mid-avg-diff*np.cos(alpha))*(y[:, None]/np.sin(alpha))**2
    z[..., 2] = mid[..., 2]*y/np.sin(alpha)
    r = np.arccos(np.clip(x, -1., 1.))[:, None]
    linear = np.where(r <= alpha, left+(mid-left)*r/alpha,
                      right+(mid-right)*(np.pi-r)/(np.pi-alpha))
    linear[..., 2] *= np.sign(y)
    return {name: permeability(c, theta) for name, c in
            (("rigid", left), ("two", ends), ("linear", linear), ("three", z))}


def angular_interpolant(anchors, alpha, theta, n=4):
    """M >= 3 ordered anchors on [0, pi/n], including both endpoints.

    Interpolate the even components as polynomials in cos(n*theta) of
    degree M-1. Fit v/sin(n*theta) on the interior nodes to degree M-3.
    A low-order model: avoid clustered nodes and large Vandermonde systems.
    """
    alpha, theta = np.asarray(alpha, float), np.atleast_1d(np.asarray(theta, float))
    if (n not in (4, 6) or alpha.ndim != 1 or theta.ndim != 1 or len(alpha) < 3
            or not np.isfinite(alpha).all() or not np.isfinite(theta).all()
            or abs(alpha[0]) > 1e-12 or abs(alpha[-1]-np.pi/n) > 1e-12
            or (np.diff(alpha) <= 0).any() or np.shape(anchors)[-3:] != (len(alpha), 2, 2)):
        raise ValueError("invalid ordered calibration data")
    v = coordinates(anchors, alpha)
    x, y = np.cos(n*alpha), np.cos(n*theta)
    def weights(nodes):
        def design(t):
            return np.polynomial.chebyshev.chebvander(t, len(nodes)-1)
        return np.linalg.solve(design(nodes).T, design(y).T).T
    out = weights(x) @ v
    w = weights(x[1:-1]) * np.sin(n*theta)[:, None]/np.sin(n*alpha[1:-1])
    out[..., 2] = (w @ v[..., 1:-1, 2:3])[..., 0]
    return permeability(out, theta)
