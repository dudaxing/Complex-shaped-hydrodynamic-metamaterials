"""Mixed Darcy response of flat laminates and independent P1 validation.

Run from the repository root with python -m verification.band_laminate.
Only the last experiment accesses the archived V6 catalogue. No device solves.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import expm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from reproduction.geometry import device_region_masks, get_device_boundaries, unit_centroids_mm

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
I = np.eye(2)
J = np.array([[0., -1.], [1., 0.]])
N40 = "38a13bf75838086cfc32d3edddf1dfb49212e1e2"


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.shape[-2:] != (2, 2) or not np.isfinite(x).all():
        raise ValueError("finite 2 by 2 matrix required")
    return x


def _frame(normal):
    if normal is None:
        return I
    n = np.asarray(normal, dtype=float)
    if n.shape[-1:] != (2,) or not np.isfinite(n).all():
        raise ValueError("finite 2D normal required")
    s = np.linalg.norm(n, axis=-1, keepdims=True)
    if np.any(s <= 0):
        raise ValueError("zero normal")
    n = n/s
    return np.stack((n, n @ J.T), axis=-1)


def local(K, normal=None):
    """Return K in the (n, t) frame with t a +90 degree rotation of n."""
    R = _frame(normal)
    return R.swapaxes(-1, -2) @ _matrix(K) @ R


def mixed(K, normal=None):
    """Map (u_n, g_t) to (g_n, u_t) for u=K g, g=-grad(p)."""
    k = local(K, normal)
    if not np.allclose(k, k.swapaxes(-1, -2), rtol=1e-11, atol=1e-13):
        raise ValueError("symmetric conductivity required")
    x, y, z = k[..., 0, 0], k[..., 0, 1], k[..., 1, 1]
    if (x <= 0).any() or (x*z <= y*y).any():
        raise ValueError("positive definite conductivity required")
    T = np.empty_like(k)
    T[..., 0, 0], T[..., 0, 1] = 1/x, -y/x
    T[..., 1, 0], T[..., 1, 1] = y/x, z-y*y/x
    return T


def unmixed(T, normal=None):
    """Invert the mixed response and return a tensor in the original frame."""
    T = _matrix(T)
    a, b, d = T[..., 0, 0], T[..., 1, 0], T[..., 1, 1]
    if (a <= 0).any() or (d <= 0).any() or not np.allclose(-T[..., 0, 1], b,
                                                          rtol=1e-11, atol=1e-13):
        raise ValueError("inadmissible mixed response")
    k = np.empty_like(T)
    k[..., 0, 0], k[..., 0, 1] = 1/a, b/a
    k[..., 1, 0], k[..., 1, 1] = b/a, d+b*b/a
    R = _frame(normal)
    return R @ k @ R.swapaxes(-1, -2)


def _widths(k, h):
    w = np.ones(k.shape[:-2]) if h is None else np.broadcast_to(h, k.shape[:-2])
    if k.ndim < 3 or k.shape[-3] < 1 or np.any(w <= 0) or not np.isfinite(w).all():
        raise ValueError("positive finite thicknesses and at least one layer required")
    return w


def effective(K, weights=None, normal=None):
    """Thickness-weighted laminate. K shape (..., layers, 2, 2), one normal per stack."""
    k = _matrix(K)
    w = _widths(k, weights)
    n = None if normal is None else np.asarray(normal)[..., None, :]
    mean = np.sum((w/w.sum(axis=-1, keepdims=True))[..., None, None]*mixed(k, n), axis=-3)
    return unmixed(mean, normal)


def transfer(K, h, kappa):
    """Propagate (u_n,g_t) for exp(i*kappa*t) along the normal, small |kappa|H."""
    k = _matrix(K)
    if k.ndim != 3:
        raise ValueError("one stack required")
    M = np.eye(2, dtype=complex)
    for width, T in zip(_widths(k, h), mixed(k)):
        M = expm(1j*kappa*width*(J @ T)) @ M
    return M


def pair_examples():
    arithmetic = np.array([[[1., b], [b, 1.]] for b in (.7, -.7)])
    shear = np.array([[[1., b], [b, 1.+b*b]] for b in (.8, -.8)])
    unequal = np.array([np.diag([2/3, .5]), np.diag([2., 1.5])])
    return {"arithmetic": arithmetic, "shear": shear, "unequal": unequal}


def jump_elements(K, widths, nx):
    """Exact area-average tensor per triangle cut by plane interfaces."""
    k = _matrix(K)
    w = _widths(k, widths)
    if k.ndim != 3:
        raise ValueError("one stack required")
    cuts = np.r_[0., np.cumsum(w)]/w.sum()
    z = (nx*cuts[:, None]-np.arange(nx)).clip(0., 1.)
    fractions = np.diff(np.stack((z*z, 2*z-z*z), axis=-1), axis=0)
    return np.einsum("sij,sab->ijab", fractions, k)[:, None]


def _assemble(elements, ny, H, L):
    """Periodic in y. Linear triangular elements use diagonal (i,j) to (i+1,j+1)."""
    nx = len(elements)
    delta, dy = H/nx, L/ny
    area = delta*dy/2.
    K = np.broadcast_to(elements, (nx, ny, 2, 2, 2)).reshape(-1, 2, 2)
    n = (nx+1)*ny
    A = np.arange(n-ny).reshape(nx, ny)
    D = np.roll(A, -1, axis=1)
    B, C = A+ny, D+ny
    ids = np.stack([A, B, C, A, C, D], axis=-1).reshape(-1, 3)
    x, y = 1./delta, 1./dy
    G = np.tile([[[-x, 0.], [x, -y], [0., y]],
                 [[0., -y], [x, 0.], [-x, y]]], (nx*ny, 1, 1))
    stiffness = area*(G @ K @ G.swapaxes(-1, -2))
    ii, jj = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
    S = coo_matrix((stiffness.ravel(), (ii.ravel(), jj.ravel())), shape=(n, n)).tocsc()
    return S, ids, G, K, area


def _mixed_solution(elements, ny, H, L):
    """Solve ± unit normal flux and ± unit tangential gradient separately."""
    S, ids, G, K, area = _assemble(elements, ny, H, L)
    rhs = np.zeros((S.shape[0], 2))
    rhs[:ny, 0], rhs[-ny:, 0] = L/ny, -L/ny
    np.add.at(rhs[:, 1], ids.ravel(), (area*(G @ K)[..., 1]).ravel())
    rhs = np.column_stack((rhs, -rhs))
    p = np.zeros_like(rhs)
    # Remove one pressure gauge. Physical p equals periodic p minus g_t*y.
    p[1:] = splu(S[1:, 1:]).solve(rhs[1:])
    loads = np.column_stack((I, -I))
    g = -G.swapaxes(-1, -2) @ p[ids]
    g[:, 1] += loads[1]
    u = K @ g
    inputs = np.stack((u[:, 0].mean(axis=0), g[:, 1].mean(axis=0)))
    response = np.stack(((p[:ny]-p[-ny:]).mean(axis=0)/H, u[:, 1].mean(axis=0)))
    checks = dict(input=float(np.max(abs(inputs-loads))),
                  sign=float(np.max(abs(response[:, :2]+response[:, 2:]))),
                  balance=float(np.max(abs(S @ p-rhs))),
                  pressure=float(np.max(abs(response[0]-g[:, 0].mean(axis=0)))))
    q = np.stack([u[:, 0, :2], g[:, 1, :2]], axis=1)
    return response[:, :2], checks, q


def flat_fem(elements, ny, H=1., L=1.):
    return _mixed_solution(elements, ny, H, L)[:2]


def response_bound(K):
    """Bound ||R - mean(T)||_2. Last spatial axes are normal then tangent."""
    T = mixed(K)
    if T.ndim < 4:
        raise ValueError("normal and tangent axes required")
    delta = T-T.mean(axis=-3, keepdims=True)
    Dinv = I/np.diagonal(T, axis1=-2, axis2=-1)[..., None, :]
    tr = delta.swapaxes(-1, -2)
    A = (delta @ Dinv @ tr).mean(axis=(-4, -3))
    B = (tr @ Dinv @ delta).mean(axis=(-4, -3))
    return np.sqrt(np.linalg.eigvalsh(A)[..., -1]*np.linalg.eigvalsh(B)[..., -1])


def strip_check(K, n):
    """Piecewise-constant patch on a square periodic strip, n fit elements per side."""
    nx, ny = K.shape[:2]
    if n % nx or n % ny:
        raise ValueError("grid must fit all material interfaces")
    fine = np.repeat(np.repeat(K, n//nx, axis=0), n//ny, axis=1)
    result, checks, q = _mixed_solution(fine[:, :, None], n, 1., 1.)
    T = mixed(fine)
    reference = T.mean(axis=(0, 1))
    delta = (T-T.mean(axis=1, keepdims=True))[:, :, None]
    e = q.reshape(n, n, 2, 2, 2)-I
    power = e.swapaxes(-1, -2) @ T[:, :, None] @ (e+I)
    covariance = (delta @ e).mean(axis=(0, 1, 2))
    power = power.mean(axis=(0, 1, 2))
    checks.update(power=float(np.max(abs((power+power.T)/2))),
                  mean_q=float(np.max(abs(e.mean(axis=(1, 2))))),
                  covariance=float(np.max(abs(result-reference-covariance))))
    bound = float(response_bound(K))
    actual = float(np.linalg.norm(result-reference, 2))
    if actual > bound+1.e-8 or max(checks.values()) > 1.e-8:
        raise ArithmeticError("failed periodic-strip identity or bound")
    return dict(n=n, observed=actual, bound=bound, checks=checks)


def harmonic_fem(elements, ny, H=1., L=2*np.pi):
    """Complex normal fluxes at the ends for boundary pressures exp(i*2pi*y/L), 0."""
    S = _assemble(elements, ny, H, L)[0]
    p = np.zeros(S.shape[0], complex)
    mode = np.exp(2j*np.pi*np.arange(ny)/ny)
    p[:ny] = mode
    rhs = -(S[ny:-ny, :ny] @ mode)
    lu = splu(S[ny:-ny, ny:-ny])
    p[ny:-ny] = lu.solve(rhs.real)+1j*lu.solve(rhs.imag)
    reactions = S @ p
    return np.array([np.vdot(mode, reactions[:ny]), -np.vdot(mode, reactions[-ny:])])/L


def harmonic_exact(K, widths, L=2*np.pi):
    kappa = 2*np.pi/L
    M = transfer(K, widths, kappa)
    q0 = np.array([1j*kappa*M[1, 1]/M[1, 0], -1j*kappa])
    return np.array([q0[0], (M @ q0)[0]])


def rms(residual):
    """RMS output for unit excitations of the two mixed channels."""
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=(-2, -1)))/2))


def smooth_elements(nx):
    s = (np.arange(nx)[:, None]+np.array([2., 1.])/3)/nx
    K = np.empty((nx, 2, 2, 2))
    K[..., 0, 0], K[..., 1, 1] = 1.+s, 1.2+.3*s
    K[..., 0, 1] = K[..., 1, 0] = .45*s
    log2 = np.log(2.)
    b = .45*(1.-log2)
    exact = np.array([[log2, -b], [b, 1.35-.45**2*(log2-.5)]])
    return K[:, None], exact


def checker(n, shear=.8):
    if n % 2:
        raise ValueError("even resolution required")
    split = np.arange(n) >= n//2
    order = np.logical_xor(split[:, None], split[None, :]).astype(int)
    pair = np.array([[[1., b], [b, 1.+b*b]] for b in (shear, -shear)])
    return pair[order][:, :, None]


def planar_study():
    examples = pair_examples()
    pairs = {}
    for name, K in examples.items():
        T = mixed(K)
        test, checks = flat_fem(jump_elements(K, [1, 1], 12), 8)
        rows = []
        for wave in .8*2.**(-np.arange(6)):
            hom = transfer(I[None], [1], wave)
            forward = transfer(K, [.5, .5], wave)
            reverse = transfer(K[::-1], [.5, .5], wave)
            rows.append(dict(kappa_H=wave, vs_I=np.linalg.norm(forward-hom),
                             vs_reverse=np.linalg.norm(forward-reverse)))
        pairs[name] = dict(K=K.tolist(), det=np.linalg.det(K).tolist(),
                           arithmetic=K.mean(axis=0).tolist(), mean_T=T.mean(axis=0).tolist(),
                           effective=effective(K).tolist(), P1=test.tolist(), checks=checks,
                           transfer=rows)
    errors = []
    material = examples["unequal"]
    exact_jump = np.average(mixed(material), axis=0, weights=[1, 2])
    for n in [6, 12, 24, 48, 96, 192]:
        fit, cut = (flat_fem(jump_elements(material, [1, 2], m), max(4, n//4))[0]
                    for m in (n, n+1))
        field, exact = smooth_elements(n)
        smooth = flat_fem(field, max(4, n//4))[0]
        errors.append(dict(n=n, aligned=rms(fit-exact_jump), cut=rms(cut-exact_jump),
                           graded=rms(smooth-exact)))
    modes = dict(examples, skew=np.stack([examples["shear"][0], material[1]]))
    tangential = []
    for n in [8, 16, 32, 64, 128]:
        test, checks = flat_fem(checker(n), n)
        row = dict(n=n, response=test.tolist(), miss=rms(test-I), checks=checks, flux_errors={})
        for name, K in modes.items():
            exact = harmonic_exact(K, [.5, .5])
            result = harmonic_fem(jump_elements(K, [1, 1], n), n)
            row["flux_errors"][name] = float(np.linalg.norm(result-exact)/np.linalg.norm(exact))
        tangential.append(row)
    amplitude = [dict(shear=b, **strip_check(checker(2, b)[:, :, 0], 64))
                 for b in .8*2.**(-np.arange(6))]
    return dict(pairs=pairs, unit_square=errors, checker_and_fourier=tangential,
                amplitude=amplitude)


def _faces(shell, neighbor):
    """Directed steps into the shell from every shell/neighbor contact."""
    coords = np.argwhere(shell)
    directions = np.vstack((np.eye(2, dtype=int), -np.eye(2, dtype=int)))
    before = coords[:, None, :]-directions
    inside = np.all((before >= 0) & (before < shell.shape), axis=-1)
    hits = np.zeros_like(inside)
    hits[inside] = neighbor[tuple(before[inside].T)]
    cell, step = np.where(hits)
    first = coords[cell]
    inward = directions[step]
    second = first+inward
    use = np.all((second >= 0) & (second < shell.shape), axis=-1)
    use[use] &= shell[tuple(second[use].T)]
    return np.unique(first, axis=0), first, inward, use


def _fixture(first, inward, K, T):
    """An equal-thickness background / contact / adjacent shell laminate."""
    pos = np.argmax(np.sum((T-I)**2, axis=(-2, -1)))
    point, step = first[pos], inward[pos]
    raw = K[tuple(np.stack([point, point+step]).T)]
    k = np.concatenate([I[None], local(raw, step)])
    ref = mixed(k).mean(axis=0)
    tests = []
    for stack in (k, k[::-1]):
        test, checks = flat_fem(jump_elements(stack, [1, 1, 1], 12), 6, H=1.7)
        tests.append(dict(miss=rms(ref-test), **checks))
    return dict(ij=point.tolist(), inward=step.tolist(), K_local=k.tolist(),
                mean_T=ref.tolist(), forward=tests[0], reverse=tests[1])


def _strips(first, inward, K):
    """Take all straight 3-face runs with a shell cell behind each contact."""
    available = {tuple(a)+tuple(b) for a, b in zip(first, inward)}
    strips, centers = [], []
    for center, step in zip(first, inward):
        tangent = np.array([-step[1], step[0]])
        line = center + np.arange(-1, 2)[:, None]*tangent
        if not all(tuple(p)+tuple(step) in available for p in line):
            continue
        xyz = line[None]+np.arange(-1, 2)[:, None, None]*step
        raw = K[xyz[..., 0], xyz[..., 1]]
        np.testing.assert_array_equal(raw[0], np.tile(I, (3, 1, 1)))
        strips.append(local(raw, step))
        centers.append((center.tolist(), step.tolist()))
    if not strips:
        raise ValueError("no straight three-face runs")
    bound = response_bound(np.stack(strips))
    index = np.argmax(bound)
    ij, step = centers[index]
    return dict(count=len(strips), bound_median=float(np.median(bound)), ij=ij, inward=step,
                worst_bound=[strip_check(strips[index], n) for n in (12, 24, 48)])


def _side(dev, edge, neighbor, shell, K, deployed):
    cells, first, inward, use = _faces(shell, neighbor)
    indices = tuple(cells.T)
    X, Y = unit_centroids_mm()
    th = np.arctan2(Y[indices], X[indices])
    radial = np.stack([np.cos(th), np.sin(th)], axis=-1)
    boundary = get_device_boundaries(dev)
    radius, derivative = boundary[edge](th), boundary[edge+2](th)
    n = (2*edge-1)*(radius[:, None]*radial-derivative[:, None]*(radial @ J.T))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    k = K[indices]
    T, P = mixed(k, n), mixed(deployed[indices], n)
    np.testing.assert_allclose(mixed(k, -n), T, rtol=0., atol=1e-12)
    np.testing.assert_allclose(unmixed(T, n), k, rtol=1.e-12, atol=1.e-12)
    F = mixed(K[tuple(first.T)], inward)
    nxt = (first+inward)[use]
    A, B = F[use], mixed(K[tuple(nxt.T)], inward[use])
    possible = np.maximum(A[:, 0, 0], A[:, 1, 1]) < 2.
    reduces = np.linalg.norm(A+B-2*I, axis=(-2, -1)) < np.linalg.norm(A-I, axis=(-2, -1))
    det = np.linalg.det(k)
    return dict(cells=len(cells), faces=len(first), direct_rms=rms(T-I), deployed_rms=rms(P-I),
                label_rms=rms(T-P), signed_mean=rms(T.mean(axis=0)-I),
                airm_mean=float(np.linalg.norm(np.log(np.linalg.eigvalsh(k)), axis=1).mean()),
                det_range=[float(det.min()), float(det.max())],
                cartesian=dict(rms=rms(F-I), pairs=len(A), pair_rms=rms((A+B)/2-I),
                               feasible=int(possible.sum()), reduces=int(reduces.sum())),
                fixture=_fixture(first[use], inward[use], K, A),
                strips=_strips(first[use], inward[use], K))


def _read(name):
    return json.loads((DATA/name).read_text(encoding="utf8"))


def real_study():
    """Recover accepted layouts by original row and verify against the direct N40 panel."""
    from .lattice_coupling import matrices
    from .neighbor_fields import geometry_id
    from .replay_neighbors import recover
    from .study_lattice_mfdco import DEVICES, REV, TENSOR_KEYS, v6_catalog

    report = _read("port_mfdco_results.json")
    audit = _read("port_interfaces.json")
    if not REV == report["V6"] == audit["v6_commit"] == N40:
        raise ValueError("unexpected reference")
    with np.load(DATA/"port_mfdco_layouts.npz", allow_pickle=False) as archive:
        ar = dict(archive)
    with TemporaryDirectory() as tmp:
        raw = v6_catalog(Path(tmp)/"catalog")
    direct = matrices(*(raw[key] for key in TENSOR_KEYS))
    packed = BytesIO()
    np.save(packed, direct, allow_pickle=False)
    digest = sha256(packed.getbuffer()).hexdigest()
    if digest != _read("neighbor_budget_results.json")["direct_sha256"]:
        raise ValueError("wrong N40 catalogue")
    for key in ("shape_id", "params"):
        np.testing.assert_array_equal(raw[key][ar["ids"]], ar[key])
    pred = matrices(*(ar[key] for key in TENSOR_KEYS))
    result = dict(V6=REV, direct_sha256=digest, cases={})
    for dev in DEVICES:
        core, shell, outer = device_region_masks(*unit_centroids_mm(), dev)
        for arm in ("free", "matched"):
            name = f"{dev}_{arm}"
            case = report["cases"][name]
            j = case["validation"]["selected"]["port6"]
            key = geometry_id(*recover(ar, name, j))
            if key != case["search"]["rows"][j]["key"]:
                raise ValueError("geometry digest mismatch")
            np.testing.assert_array_equal(ar[name+"_shell"], shell)
            ids = ar[name][j]
            K = np.tile(I, (*shell.shape, 1, 1))
            P = K.copy()
            K[shell] = direct[ids]
            P[shell] = pred[np.searchsorted(ar["ids"], ids)]
            row = dict(port6=j, geometry=key)
            for edge, (side, neighbor) in enumerate((("inner", core), ("outer", outer))):
                stats = _side(dev, edge, neighbor, shell, K, P)
                previous = audit["cases"][name]["rows"][j][side]["mean"]["direct"]
                np.testing.assert_allclose(stats["airm_mean"], previous, rtol=0, atol=1.e-10)
                row[side] = stats
            result["cases"][name] = row
    return result


def plot(result):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    planar = result["planar"]
    cases = result["archive"]["cases"]
    devices = list(dict.fromkeys(k.rsplit("_", 1)[0] for k in cases))
    navy, teal, red, gray = "#1f436d", "#007e78", "#bb4d1e", "#52677c"
    with mpl.rc_context({"font.size": 10, "axes.titleweight": "bold", "axes.titlepad": 12,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#97a7b7", "text.color": "#172c42",
                         "axes.labelcolor": "#293f54", "xtick.color": gray, "ytick.color": gray,
                         "legend.frameon": False, "legend.fontsize": 9}):
        fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), layout="constrained")
        fig.set_constrained_layout_pads(w_pad=.16, h_pad=.12, wspace=.025, hspace=.03)
        for ax, title in zip(axes.flat, ("a   Pressure FEM convergence", "b   Tangential Fourier mode",
                                         "c   Opposite shear in two columns", "d   Inner shell contacts",
                                         "e   Outer shell contacts", "f   Periodic 3 × 3 patches")):
            ax.set_title(title, loc="left")
            ax.grid(True, which="major", axis="y", color="#e3e9ee", linewidth=.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=3)

        ax = axes[0, 0]
        rows = planar["unit_square"]
        ax.loglog([r["n"]+1 for r in rows], [r["cut"] for r in rows], "s-", color=red,
                  label="Cut interface · mixed RMS")
        ax.loglog([r["n"] for r in rows], [r["graded"] for r in rows], "o-", color=navy,
                  label="Smooth profile · mixed RMS")
        modes = planar["checker_and_fourier"]
        ax.loglog([r["n"] for r in modes], [r["flux_errors"]["skew"] for r in modes],
                  "^-", color=teal, label="Harmonic flux · relative")
        ax.set(xlabel="Elements in the normal direction", ylabel="Error", xticks=[8, 16, 32, 64, 128])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.legend(loc="lower left")

        ax = axes[0, 1]
        for name, color, mark, label in [("arithmetic", red, "s", r"Mean $K=I$"),
                                         ("unequal", navy, "o", r"Mean $T=I$, unequal det")]:
            rows = planar["pairs"][name]["transfer"]
            ax.loglog([r["kappa_H"] for r in rows], [r["vs_I"] for r in rows],
                      mark+"-", color=color, label=label)
        ax.set(xlabel=r"Dimensionless wavenumber $|\kappa|H$", ylabel=r"$\|M-M_I\|_F$")
        ax.legend(loc="upper left")
        ax.text(.98, .035, "Matched, equal det\nerror < 10⁻¹⁵", transform=ax.transAxes,
                ha="right", color=teal)

        ax = axes[0, 2]
        amp = planar["amplitude"]
        x = [r["shear"] for r in amp]
        ax.loglog(x, [r["bound"] for r in amp], "--", lw=1.8, color=red, label=r"Bound $b^2$")
        ax.loglog(x, [r["observed"] for r in amp], "o-", color=navy, label=r"FEM, $64^2$ mesh")
        ax.set(xlabel=r"Shear amplitude $b$", ylabel=r"$\|\mathcal{R}-\langle T\rangle\|_2$")
        ax.legend(loc="upper left")
        for chart in axes[0, 1:]:
            chart.set_xticks(x, [f"{v:g}" for v in x])

        for ax, side in zip(axes[1, :2], ("inner", "outer")):
            ypos = np.arange(6)
            for arm, shift, color in (("free", -.18, navy), ("matched", .18, teal)):
                vals = [cases[f"{d}_{arm}"][side]["direct_rms"] for d in devices]
                ax.barh(ypos+shift, vals, height=.32, color=color, label=arm.capitalize())
            labels = [s.replace("circ_", "Circ. ").replace("comp_", "Comp. ")
                      .replace("rot", "rotator").replace("conc", "conc.") for s in devices]
            ax.set_yticks(ypos, labels)
            ax.set_ylim(5.55, -1.6)
            ax.set_xlabel("Per-cell mixed RMS vs. background")
            ax.grid(False)
            ax.grid(axis="x", color="#e3e9ee")
            ax.legend(loc="upper left", ncol=2)

        ax = axes[1, 2]
        for side, color, marker in (("inner", navy, "o"), ("outer", teal, "s")):
            runs = [row[side]["strips"]["worst_bound"][-1] for row in cases.values()]
            ax.scatter([r["bound"] for r in runs], [r["observed"] for r in runs],
                       c=color, marker=marker, edgecolors="white", alpha=.9, s=48,
                       label=side.capitalize())
        ax.set(xscale="log", yscale="log", xlabel="Theoretical upper bound",
               ylabel=r"Observed $\|\mathcal{R}-\langle T\rangle\|_2$")
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], "--", color=red, linewidth=1.3, label="Equality")
        ax.set(xlim=(lo, hi), ylim=(lo, hi))
        ax.legend(loc="lower right")
        fig.savefig(HERE/"figures"/"band_laminate.png", dpi=180)
        plt.close(fig)


def main():
    result = dict(planar=planar_study(), archive=real_study())
    path = DATA/"band_laminate_results.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    plot(result)
    print(path)


if __name__ == "__main__":
    main()
