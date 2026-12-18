"""Nested V6 coordinate families with optional first-order interface matching."""
from functools import lru_cache

import numpy as np

from reproduction.geometry import get_device_boundaries
from reproduction.transforms import rotate_polar_tensor


GATE = .08
_COMMON = [(-1.4, 1.4), (-1.2, 1.2), (-2.5, 2.5)]
_D = (-1., 1.5)
_BETA = (-.58, .45)
_AMPLITUDE = { # d for seeds 0, 1, 2
    "circ_cloak": (.2, 0., .8), "circ_conc": (.8, 0., 1.),
    "comp_cloak": (.2, 0., .8), "comp_conc": (.9, 0., 1.),
    "comp_rot": (0., .4, .9),
}


def bounds(dev):
    """Coordinate bounds in V6 order followed by profile coefficients."""
    if dev == "circ_rot":
        return _COMMON + [(.85, 2.15), (.85, 2.05), (-1., 1.), _BETA, _D, _D, _BETA]
    if dev not in _AMPLITUDE:
        raise ValueError(f"unknown device {dev}")
    return _COMMON + [(.14, 2.6)] + ([(-.8, 1.15)] if dev.startswith("comp") else []) + [_D]


def free(dev, matched):
    fixed = (0, 1, 5, 6) if dev == "circ_rot" else (0, 1)
    return [i for i in range(len(bounds(dev))) if not matched or i not in fixed]


def project(dev, x):
    """Project onto the matched subspace without adjusting any free coordinate."""
    y = np.array(x, dtype=float, copy=True)
    if y.shape != (len(bounds(dev)),):
        raise ValueError("wrong map dimension")
    y[0], y[1] = 0., -1.
    if dev == "circ_rot":
        y[5], y[6] = -1., 0.
    return y


def initial(cap, dev, seed=0):
    """Start both arms with the same free entries. Call project for the matched arm."""
    if seed not in (0, 1, 2):
        raise ValueError("expected seed 0, 1 or 2")
    x = np.array(cap._initial_codesign_vec(dev), dtype=float)
    if dev == "circ_rot":
        x[4] = (1.57, 1.45, 1.50)[seed]
        x[6] = (-.08, -.41, -.16)[seed]
        extra = [(.9, .85, -.41), (0., 0., 0.), (.45, 1., -.25)][seed]
        return np.r_[x, extra]
    if seed == 1 and dev in ("circ_conc", "comp_conc"):
        x[3] = 1.5 if dev == "circ_conc" else 1.61
    return np.r_[x, _AMPLITUDE[dev][seed]]


def profile(s, a, b, c, d):
    z = 2.*s-1.
    t = s*(1.-s)
    return 1.+a*z+b*(1.-6.*t)+c*t*z+d*(1.125*(1.-z**8)-6.*t)


def _geometry(dev, theta):
    r1, r2, dr1, dr2 = get_device_boundaries(dev)
    inner, outer = r1(theta), r2(theta)
    return inner, outer, np.log(outer/inner), dr1(theta)/inner, dr2(theta)/outer


def _factors(dev, x, s, theta, span, g1, g2):
    """Jacobian of the physical-to-virtual map in log-polar coordinates."""
    if dev == "circ_rot":
        a, b, c, angle, eta, br, beta, dt, dr, smooth = x
        q = profile(s, a, b, c, dt)
        p = profile(s, 0., br, 0., dr)
        t = s*(1.-s)
        h = t*(beta+4.*smooth*t)
        dh = (1.-2.*s)*(beta+8.*smooth*t)
        return (1.-np.log(eta)*p/span, 0.,
                (angle*q+dh*np.sin(4.*theta))/span, 1.+4.*h*np.cos(4.*theta))
    p = profile(s, *x[:3], x[-1])/span
    gamma = (1.-s)*g1 + s*g2
    alpha = np.log(x[3])
    angle = x[4] if dev.startswith("comp") else 0.
    return 1.-alpha*p, alpha*p*gamma, angle*p, 1.-angle*p*gamma


def jacobian(dev, x, s, theta):
    """Shell-side normalized Jacobian including the two limiting interfaces."""
    theta, s = np.broadcast_arrays(theta, s)
    return _factors(dev, x, s, theta, *_geometry(dev, theta)[2:])


@lru_cache(maxsize=6)
def _check_grid(dev):
    n = 256 if dev.startswith("comp") else 2
    theta = np.linspace(0., 2.*np.pi, n, endpoint=False)[None, :]
    if dev == "circ_rot":
        theta = np.array([[0., np.pi/4.]])
    return np.linspace(0., 1., 129)[:, None], theta, *_geometry(dev, theta)[2:]


def kfunc(cap, dev, x):
    """V6-compatible tensor callable, common bounds and gate for both arms."""
    lo, hi = np.asarray(bounds(dev)).T
    x = np.array(x, dtype=float, copy=True)
    if x.shape != lo.shape or not np.all((lo <= x) & (x <= hi)):
        raise ValueError("bounds: map parameters")
    if dev == "circ_rot" and abs(x[6])+abs(x[9]) >= 1.-GATE:
        raise ValueError("bounds: angular modulation")
    a, b, c, d = _factors(dev, x, *_check_grid(dev))
    if np.min(a*d-b*c) <= GATE:
        raise ValueError("bounds: shell Jacobian")

    def tensor(X, Y):
        X, Y = np.broadcast_arrays(X, Y)
        r, theta = np.hypot(X, Y), np.arctan2(Y, X)
        inner, outer, span, g1, g2 = _geometry(dev, theta)
        sh = (inner < r) & (r < outer)
        xx, xy, yy = np.ones_like(r), np.zeros_like(r), np.ones_like(r)
        if sh.any():
            s = np.log(r[sh]/inner[sh])/span[sh]
            a, b, c, d = _factors(dev, x, s, theta[sh], span[sh], g1[sh], g2[sh])
            det = a*d-b*c
            if np.min(det) <= GATE:
                raise ValueError("bounds: discrete shell Jacobian")
            xx[sh], xy[sh], yy[sh] = rotate_polar_tensor(
                (d*d+b*b)/det, -(d*c+a*b)/det, (a*a+c*c)/det, theta[sh])
        return xx, xy, yy

    return tensor


def _profile_bounds(a, b, c, d):
    """Upper bounds for |P|, |P'| and |P''| from |2s-1| <= 1."""
    a, b, c, d = map(abs, (a, b, c, d))
    return (1.+a+b+.25*c+1.5*d, 2.*a+6.*b+c+24.*d, 12.*b+6.*c+240.*d)


def certificate(dev, x, ns=256, nt=1024):
    """A posteriori lower bound for det J throughout the shell, up to roundoff.

    ns, nt are interval counts in normalized radius and polar angle. Circular
    families use exact angular extrema. See PORT_MAPS_ZH.md for derivative bounds.
    """
    if ns < 1 or nt < 16:
        raise ValueError("need ns>=1, nt>=16")
    s = np.linspace(0., 1., ns+1)[:, None]
    if dev.startswith("comp"):
        theta = np.linspace(0., 2.*np.pi, nt, endpoint=False)[None, :]
    else:
        theta = np.array([[0., np.pi/4.]])
    span, g1, g2 = _geometry(dev, theta)[2:]
    a, b, c, d = _factors(dev, x, s, theta, span, g1, g2)
    sampled = float(np.min(a*d-b*c))
    if not np.isfinite(sampled):
        raise ArithmeticError("Nonfinite determinant")
    if dev == "circ_rot":
        p, dp, ddp = _profile_bounds(0., x[5], 0., x[8])
        w = abs(np.log(x[4]))/float(span.min())
        beta, smooth = abs(x[6]), abs(x[9])
        mss = (w*ddp*(1.+beta+smooth) + 8.*w*dp*(beta+2.*smooth)
               + 4.*(1.+w*p)*(2.*beta+8.*smooth))
        angular = 0.
    else:
        p, dp, ddp = _profile_bounds(*x[:3], x[-1])
        angle = abs(x[4]) if dev.startswith("comp") else 0.
        # R_i/c_i = constant + harmonics. Each row bounds R_i'/R_i,
        # R_i''/R_i, R_i'''/R_i using sums of harmonic amplitudes.
        v, u, w = np.array([[10., 24., 64.], [13., 55., 259.]]).T / [12., 11.]
        v1 = u+v**2
        v2 = w+3.*u*v+2.*v**3
        h = 2.*np.pi/nt if dev.startswith("comp") else 0.
        d1, d2 = sum(v), sum(v1)
        span_min = float(span.min()) - d2*h*h/8.
        if span_min <= 0.:
            raise ValueError("Increase nt for a positive lower bound on log width")
        n = abs(np.log(x[3]))+angle*max(v)
        n1, n2 = angle*max(v1), angle*max(v2)
        mss = (ddp*n+2.*dp*angle*d1)/span_min
        mtt = p*(n2/span_min+(2.*n1*d1+n*d2)/span_min**2
                 +2.*n*d1**2/span_min**3)
        angular = h*h*mtt/8.
    error = float(mss/(8.*ns**2)+angular)
    return dict(sample_min=sampled, interpolation_bound=error, lower_bound=sampled-error)
