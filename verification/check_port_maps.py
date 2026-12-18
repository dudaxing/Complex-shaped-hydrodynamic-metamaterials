"""Audit six coordinate families independently of matching and device solvers."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from reproduction.geometry import get_device_boundaries
from .port_maps import (GATE, bounds, certificate, free, initial, jacobian, kfunc,
                        project)
from .study_lattice_mfdco import DATA, DEVICES, REV, archived_workflow, dump


def _integral(s, a, b, c, d):
    """Integral from zero to s, written independently of the tensor formula."""
    return (s+a*(s*s-s)+b*(2*s**3-3*s*s+s)-.5*c*s*s*(1-s)**2
            +d*(9*s/8-((2*s-1)**9+1)/16-3*s*s+2*s**3))


def inverse_xy(dev, x, X, Y):
    """Smooth extension of the *shell* formula through both interfaces."""
    r, th = np.hypot(X, Y), np.arctan2(Y, X)
    inner, outer = get_device_boundaries(dev)[:2]
    s = np.log(r/inner(th))/np.log(outer(th)/inner(th))
    if dev == "circ_rot":
        a, b, c, angle, eta, br, beta, dt, dr, smooth = x
        u = 1.-_integral(s, 0., br, 0., dr)
        v = 1.-_integral(s, a, b, c, dt)
        t = s*(1.-s)
        phi = th-angle*v+(beta*t+4.*smooth*t*t)*np.sin(4.*th)
    else:
        eta = x[3]
        u = 1.-_integral(s, *x[:3], x[-1])
        phi = th-(x[4] if dev.startswith("comp") else 0.)*u
    rho = r*eta**u
    return np.stack([rho*np.cos(phi), rho*np.sin(phi)], axis=-1)


def fd(dev, x, X, Y, h=2.e-6):
    dx = inverse_xy(dev, x, X+h, Y)-inverse_xy(dev, x, X-h, Y)
    dy = inverse_xy(dev, x, X, Y+h)-inverse_xy(dev, x, X, Y-h)
    return np.stack([dx, dy], axis=-1)/(2.*h)


def _matrix(xx, xy, yy):
    return np.stack([xx, xy, xy, yy], axis=-1).reshape(*xx.shape, 2, 2)


def _max_norm(a):
    return float(np.max(np.linalg.norm(a, axis=(-2, -1))))


def interfaces(dev, x):
    th = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    if dev == "circ_rot":
        angle, eta = x[3:5]
    else:
        eta = x[3]
        angle = x[4] if dev.startswith("comp") else 0.
    c, s = np.cos(angle), np.sin(angle)
    target = eta*np.array([[c, s], [-s, c]])
    result = {}
    for j, radius in enumerate(get_device_boundaries(dev)[:2]):
        r = radius(th)
        X, Y = r*np.cos(th), r*np.sin(th)
        expected = np.eye(2) if j else target
        exact = np.stack([X, Y], -1) @ expected.T
        a, b, u, d = jacobian(dev, x, float(j), th)
        det = a*d-b*u
        k = _matrix((d*d+b*b)/det, -(d*u+a*b)/det, (a*a+u*u)/det)
        result["outer" if j else "inner"] = dict(
            position_max=float(np.max(np.abs(inverse_xy(dev, x, X, Y)-exact))),
            fd_gradient_max=_max_norm(fd(dev, x, X, Y)-expected),
            shell_K_jump_max=_max_norm(k-np.eye(2)))
    return result


def interior(dev, x, tensor):
    th = np.linspace(0., 2.*np.pi, 32, endpoint=False)[None, :]
    s = np.array([.02, .13, .25, .45, .50, .65, .84, .975])[:, None]
    inner, outer = get_device_boundaries(dev)[:2]
    r = inner(th)*(outer(th)/inner(th))**s
    X, Y = r*np.cos(th), r*np.sin(th)
    f = fd(dev, x, X, Y)
    inv = np.linalg.inv(f)
    ref = np.linalg.det(f)[..., None, None]*(inv @ inv.swapaxes(-1, -2))
    k = _matrix(*tensor(X, Y))
    rel = np.linalg.norm(k-ref, axis=(-2, -1))/np.linalg.norm(ref, axis=(-2, -1))
    return float(np.max(rel))


def verify(cap, dev, x, matched):
    points = cap.unit_centroids_mm()
    tensor = kfunc(cap, dev, x)
    k = _matrix(*tensor(*points))
    metrics = dict(x=x.tolist(), certificate=certificate(dev, x),
                   max_det_K_error=float(np.max(abs(np.linalg.det(k)-1.))),
                   min_eig_K=float(np.min(np.linalg.eigvalsh(k))),
                   fd_K_max_relative=interior(dev, x, tensor),
                   interfaces=interfaces(dev, x))
    if (metrics["certificate"]["lower_bound"] <= GATE or metrics["max_det_K_error"] > 1e-11
            or metrics["min_eig_K"] <= 0. or metrics["fd_K_max_relative"] > 1e-7):
        raise ArithmeticError((dev, metrics))
    for row in metrics["interfaces"].values():
        if row["position_max"] > 1e-12 or matched and (row["fd_gradient_max"] > 1e-7
                                                      or row["shell_K_jump_max"] > 1e-13):
            raise ArithmeticError((dev, row))
    return metrics


def audit(cap):
    report = dict(v6_commit=REV, gate=GATE, ns=256, nt=1024, devices={})
    for dev in DEVICES:
        old = cap._initial_codesign_vec(dev)
        extended = np.pad(old, (0, len(bounds(dev))-len(old)))
        points = cap.unit_centroids_mm()
        expected = cap._make_codesign_kfunc(dev, old)(*points)
        actual = kfunc(cap, dev, extended)(*points)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        entry = dict(v6_initial=old.tolist(), v6_max_abs=float(np.max(np.abs(
            np.asarray(actual)-np.asarray(expected)))), matched_free=free(dev, True), seeds=[])
        for seed in range(3):
            x = initial(cap, dev, seed)
            y = project(dev, x)
            active = free(dev, True)
            np.testing.assert_array_equal(x[active], y[active])
            entry["seeds"].append(dict(seed=seed, unrestricted=verify(cap, dev, x, False),
                                       matched=verify(cap, dev, y, True)))
        report["devices"][dev] = entry
        print(dev, "V6 max error", entry["v6_max_abs"], flush=True)
    return report


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        _, _, module = archived_workflow(Path(tmp))
        dump(DATA/"port_maps_results.json", audit(module))
