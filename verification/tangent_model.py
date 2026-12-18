"""Layout-space interpolation of path-integrated six-mode response derivatives.

The mixed difference has zero component at M20. Pilot values are obtained
on actual deployed layouts. No MAC value besides the anchor is used here.
"""
import numpy as np


def scale(first, anchor):
    # Mean squared Darcy response displacement of the two non-anchor pilots.
    return max(1.e-16, float(np.sum((first-first[anchor])**2)/(len(first)-1)))


def kernel(index, d, pilots, fields, sigma2):
    """Inner products in [one-hot identities / sqrt(shell size), D / sigma]."""
    a = np.asarray(index)
    b = np.asarray(pilots)
    return (a == b).mean(axis=-1) + (np.asarray(d)*fields).sum(axis=(-2, -1))/sigma2


class Frame:
    """Project anchored differences onto the span of measured layout directions."""
    def __init__(self, index, fields, sigma2):
        self.ids, self.d = np.asarray(index), np.asarray(fields)
        if (len(index) != len(fields) or len(index) < 2 or sigma2 <= 0 or
                self.ids.ndim != 2 or self.d.ndim != 3 or self.d.shape[-1] != 2):
            raise ValueError("invalid frame")
        self.sigma2 = sigma2
        self.x = self.d-self.d[0]
        self.a = kernel(self.ids[0], self.x[0], self.ids, self.x, sigma2)
        g = np.stack([self.cross(i, d) for i, d in zip(index[1:], fields[1:], strict=True)])
        self.gram = .5*(g+g.T)
        self.inv = np.linalg.pinv(self.gram, hermitian=True, rcond=1.e-12)

    def cross(self, i, d):
        v = kernel(i, d-self.d[0], self.ids, self.x, self.sigma2)-self.a
        return v[1:]-v[0]

    def weights(self, i, d):
        b = self.cross(i, d)
        coef = self.inv@b
        r2 = (2.*np.mean(i != self.ids[0])
              +np.sum((d-self.d[0])**2)/self.sigma2 - b@coef)
        if r2 < -1.e-8:
            raise ArithmeticError("negative projection residual")
        return coef, np.sqrt(max(0., r2))


def fit(index, fields, z, n, var):
    """Layout derivative with a Darcy baseline and R6 endpoint residuals."""
    ids = [n]+[i for i in range(len(index)) if i != n]
    f = Frame(index[ids], fields[ids], var)
    # Each response column is a path integral along one physical substitution.
    residual = z[:, ids[1:]]-z[:, [n]]-(fields[ids[1:]]-fields[n])[None]
    return f, residual


def predict(f, residual, i, d):
    a, radius = f.weights(i, d)
    return d-f.d[0]+np.einsum("p,mprc->mrc", a, residual), radius
