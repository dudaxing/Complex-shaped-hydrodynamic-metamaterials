"""Verify the leading normal moment at matched interfaces as thickness varies."""
import numpy as np

from .band_control import metric2
from .band_rule import mixed
from .collect_band import read
from .lattice_coupling import matrices
from .neighbor_fields import DATA, DEVICES
from .port_maps import _geometry, jacobian, kfunc
from .study_lattice_mfdco import dump


def segment(dev, x, edge, theta):
    """Normal, base point and one-sided T derivative in inverse millimetres."""
    r1, r2, span, g1, g2 = _geometry(dev, theta)
    r, g = (r1, g1) if not edge else (r2, g2)
    norm = np.hypot(g, 1.)
    n = np.stack((np.cos(theta)+g*np.sin(theta), np.sin(theta)-g*np.cos(theta)), -1)
    n /= norm[:, None]
    xy = np.stack((r*np.cos(theta), r*np.sin(theta)), axis=-1)
    # At J=I the derivative of det(J) J^{-1} J^{-T} is tr(A) I - A - A^T.
    tiny = 1.e-25
    a, b, c, d = jacobian(dev, x, edge+1j*tiny, theta)
    for f, ref in zip((a, b, c, d), (1., 0., 0., 1.), strict=True):
        np.testing.assert_allclose(np.real(f), ref, atol=1.e-14, rtol=0.)
    xx = np.imag(d-a)/tiny
    xy0 = -np.imag(b+c)/tiny
    # Rotate from (e_r, e_theta) into (n,t). Trace is zero.
    nn = ((1.-g*g)*xx-2.*g*xy0)/(1.+g*g)
    nt = (2.*g*xx+(1.-g*g)*xy0)/(1.+g*g)
    factor = (1.-2.*edge)*norm/(r*span)
    dt = np.stack((-nn, nt, -nn), -1)*factor[:, None]
    return xy, n, dt


def study(angles=256, order=20):
    cases = {}
    original = read("port_mfdco_results")["cases"]
    theta = (np.arange(angles)+.5)*2.*np.pi/angles
    nodes, weights = np.polynomial.legendre.leggauss(order)
    thickness = 80./2**np.arange(10)
    for dev in DEVICES:
        case = original[dev+"_matched"]
        i = case["validation"]["selected"]["port6"]
        x = case["search"]["rows"][i]["x"]
        base = kfunc(None, dev, x)
        for edge, side in enumerate(("inner", "outer")):
            pos, n, slope = segment(dev, x, edge, theta)
            errors = []
            for h in thickness*.001:
                step = (1.-2.*edge)*n[:, None, :]*h*(1.+nodes[None, :, None])/2.
                u, v = np.moveaxis(pos[:, None]+step, -1, 0)
                r1, r2 = _geometry(dev, np.arctan2(v, u))[:2]
                r = np.hypot(u, v)
                if not np.all((r > r1) & (r < r2)):
                    raise ValueError("a sampled point left the shell")
                t = mixed(matrices(*base(u, v)), n[:, None, :])
                jump = np.einsum("ijk,j->ik", t, weights/2.)-np.array([1., 0., 1.])
                errors.append([float(np.mean(metric2(e))) for e in (jump, jump-.5*h*slope)])
            cases[dev+"_"+side] = np.sqrt(errors).tolist()
    mean = np.sqrt(np.mean(np.square(list(cases.values())), axis=0))
    return dict(angles=angles, order=order, thickness_um=thickness.tolist(), cases=cases,
                rms=mean.tolist(), rates=np.log2(mean[:-1]/mean[1:]).tolist())


if __name__ == "__main__":
    a = study()
    b = study(order=32)
    diff = abs(np.array(list(a["cases"].values()))-np.array(list(b["cases"].values())))
    a["max_rms_difference_32"] = float(diff.max())
    dump(DATA/"band_thickness.json", a)
    print(np.column_stack((a["thickness_um"], a["rms"])))
    print(a["rates"][-1], a["max_rms_difference_32"])
    print(a["cases"]["comp_cloak_inner"][0], a["cases"]["comp_cloak_outer"][0])
