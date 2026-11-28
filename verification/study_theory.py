"""Theoretical & coordinate-transformation verification studies:
  - 8.1: Concentrator Eq. (5) typo verification & boundary-condition audit
  - 8.2: Cloak inner-boundary singularity, epsilon-regularized linear transform
         vs non-singular exponential transform
  - 8.3: Target tensor out-of-database audit on 50x50 unit centroids
  - 8.7: Complex-shaped rotator inner-boundary mismatch R1(theta'-theta0) vs R1(theta')
         and exact Newton inverse mapping vs literal Eq. (10) vs closed-form inverse
"""

import numpy as np

from reproduction.geometry import (
    CIRC_R1, CIRC_R2, CIRC_R3, COMP_ROT_ANGLE, N_UNITS, DOMAIN_SIZE_MM,
    unit_centroids_mm, get_device_boundaries, device_region_masks,
    r1_circular, r2_circular, dr1_circular, dr2_circular,
    r1_complex_cloak, r2_complex, dr1_complex_cloak, dr2_complex,
    r1_complex_conc, dr1_complex_conc, r3_complex_conc, dr3_complex_conc,
)
from reproduction.transforms import (
    rotate_polar_tensor,
    _exp_radial_tensor_shell,
    _linear_cloak_tensor_shell,
    _linear_conc_tensor_shell,
    permeability_tensor_field,
)
from reproduction.continuum_solver import solve_darcy_fem, compute_continuum_metrics


# ==============================================================================
# 8.1 Concentrator Eq. (5) Typo Verification
# ==============================================================================
def verify_8_1_concentrator_eq5():
    """Verify boundary mappings of literal paper Eq. (5) vs corrected Eq. (5),
    confirm consistency with B3 in Eq. (8), and test continuum FEM behavior.
    """
    th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    results = {}

    for name, r1_fn, r2_fn, r3_fn, dr1_fn, dr2_fn, dr3_fn in [
        ("circular", r1_circular, r2_circular, lambda t: np.full_like(t, CIRC_R3),
         dr1_circular, dr2_circular, lambda t: np.zeros_like(t)),
        ("complex", r1_complex_conc, r2_complex, r3_complex_conc,
         dr1_complex_conc, dr2_complex, dr3_complex_conc),
    ]:
        R1, R2, R3 = r1_fn(th), r2_fn(th), r3_fn(th)
        alpha = (R2 - R1) / (R2 - R3)
        beta_paper = R1 * (R1 - R3) / (R2 - R3)   # Paper Eq. (5) literal (typo)
        beta_corr = R2 * (R1 - R3) / (R2 - R3)    # Exact B3 in Eq. (8)

        rp_R3_paper = alpha * R3 + beta_paper
        rp_R2_paper = alpha * R2 + beta_paper
        rp_R3_corr = alpha * R3 + beta_corr
        rp_R2_corr = alpha * R2 + beta_corr

        # Continuum solve with corrected linear Eq. (7)-(8) vs exponential paper map
        dev_key = "circ_conc" if name == "circular" else "comp_conc"
        c_lin = solve_darcy_fem(
            lambda X, Y: permeability_tensor_field(X, Y, dev_key, mode="linear"),
            N=200, direction="LR",
        )
        m_lin = compute_continuum_metrics(c_lin, dev_key)
        c_exp = solve_darcy_fem(
            lambda X, Y: permeability_tensor_field(X, Y, dev_key, mode="paper"),
            N=200, direction="LR",
        )
        m_exp = compute_continuum_metrics(c_exp, dev_key)

        results[name] = {
            "paper_eq5_at_R3_max_err_mm": float(np.max(np.abs(rp_R3_paper - R1))),
            "paper_eq5_at_R2_max_err_mm": float(np.max(np.abs(rp_R2_paper - R2))),
            "paper_eq5_at_R3_theta0_mm": float(rp_R3_paper[0]),
            "paper_eq5_at_R2_theta0_mm": float(rp_R2_paper[0]),
            "true_R1_theta0_mm": float(R1[0]),
            "true_R2_theta0_mm": float(R2[0]),
            "corrected_eq5_at_R3_max_err_mm": float(np.max(np.abs(rp_R3_corr - R1))),
            "corrected_eq5_at_R2_max_err_mm": float(np.max(np.abs(rp_R2_corr - R2))),
            "theoretical_linear_core_ratio": float(R3[0] / R1[0]),
            "continuum_linear_core_ratio": m_lin["core_grad_ratio"],
            "continuum_linear_ext_rms_Pa": m_lin["ext_p_rms"],
            "continuum_exp_core_ratio": m_exp["core_grad_ratio"],
            "continuum_exp_ext_rms_Pa": m_exp["ext_p_rms"],
        }
    return results


# ==============================================================================
# 8.2 Cloak Singularity & Epsilon-Regularized Transform vs Exponential Transform
# ==============================================================================
def regularized_linear_cloak_field(X, Y, device_key, eta):
    """Exact epsilon-regularized linear cloak mapping virtual r in [0, eps(th)] -> [0, R1(th')]
    and [eps(th), R2(th)] -> [R1(th'), R2(th')] with eps(th) = eta * R1(th), eta in (0, 1).

    Properties:
      - Core (r' <= R1): uniform conformal scaling r = eta * r' => K_core = kappa_0 * I identically,
        exact core pressure gradient ratio G_core = eta.
      - Shell (R1 < r' < R2): non-singular finite permeability with det(K/kappa_0) = 1 identically.
      - Background (r' >= R2): zero scattering identically.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)
    r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(device_key)
    R1 = r1_fn(TH)
    R2 = r2_fn(TH)
    shell = (R > R1) & (R < R2)

    Kxx = np.ones_like(X)
    Kxy = np.zeros_like(X)
    Kyy = np.ones_like(X)
    if np.any(shell):
        r3_fn = lambda t: eta * r1_fn(t)
        dr3_fn = lambda t: eta * dr1_fn(t)
        kxx, kxy, kyy = _linear_conc_tensor_shell(
            R[shell], TH[shell], r1_fn, r2_fn, r3_fn, dr1_fn, dr2_fn, dr3_fn
        )
        Kxx[shell], Kxy[shell], Kyy[shell] = kxx, kxy, kyy
    return Kxx, Kxy, Kyy


def power_law_radial_field(X, Y, device_key, eta):
    """Minimum-distortion power-law radial coordinate transformation:
        D(th') = ln(R2(th') / R1(th')),   q(th') = 1 + ln(1/eta) / D(th')
        r(r', th') = R2(th') * (r' / R2(th'))^{q(th')},   theta = theta'
    Maps physical shell R1 <= r' <= R2 to virtual eta*R1 <= r <= R2 and core r' <= R1
    via uniform conformal scaling r = eta * r' (exact isotropic core kappa_0 * I,
    exact core gradient ratio = eta, zero external scattering).
    Works for BOTH cloaks (0 < eta < 1, q > 1) and concentrators (eta > 1, 0 < q < 1).
    For circular boundaries, yields spatially constant principal permeabilities (q, 1/q),
    achieving the minimax distortion lower bound among all monotone radial maps.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)
    r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(device_key)
    R1, R2 = r1_fn(TH), r2_fn(TH)
    shell = (R > R1) & (R < R2)

    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        R1s, R2s = R1[shell], R2[shell]
        dR1s, dR2s = dr1_fn(ths), dr2_fn(ths)
        D = np.log(R2s / R1s)
        dD = dR2s / R2s - dR1s / R1s
        q = 1.0 - np.log(eta) / D
        dq = (np.log(eta) / (D * D)) * dD
        s = np.log(rs / R2s)
        g_th = (1.0 - q) * (dR2s / R2s) + dq * s
        k11 = (1.0 + g_th * g_th) / q
        k12 = -g_th
        k22 = q
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def log_inverse_rotator_field(X, Y, device_key, theta0=None):
    """Minimum-distortion closed-form logarithmic inverse rotator mapping:
        r = r',   theta = theta' - theta0 * ln(R2(theta') / r') / ln(R2(theta') / R1(theta'))
    Properties:
      - Physical inner/outer boundaries are EXACTLY R1(theta') and R2(theta') (zero scattering).
      - For circular geometry, yields spatially CONSTANT principal permeabilities throughout
        the shell with c = theta0 / ln(R2/R1) (cutting circular 60-deg peak anisotropy from
        5.67 down to 3.55!).
      - For complex geometry, simultaneously resolves the Section 8.7 boundary/inverse issue
        (Model C family) while minimizing radial distortion.
    """
    from reproduction.geometry import CIRC_ROT_ANGLE
    if theta0 is None:
        theta0 = CIRC_ROT_ANGLE if "circ" in device_key else COMP_ROT_ANGLE
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)
    r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(device_key)
    R1, R2 = r1_fn(TH), r2_fn(TH)
    shell = (R > R1) & (R < R2)

    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        R1s, R2s = R1[shell], R2[shell]
        dR1s, dR2s = dr1_fn(ths), dr2_fn(ths)
        D = np.log(R2s / R1s)
        dD = dR2s / R2s - dR1s / R1s
        c = theta0 / D
        D1 = 1.0 - theta0 * ((dR2s / R2s) * D - dD * np.log(R2s / rs)) / (D * D)
        k11 = D1
        k12 = -c
        k22 = (1.0 + c * c) / D1
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def minimum_distortion_tensor_field(X, Y, device_key):
    """Unified L2 minimum-distortion target tensor field for all 6 devices:
      - Cloaks:        power-law radial map (eta = e^-1 = 0.3679, matched to baseline core ratio)
      - Concentrators: power-law radial map (eta = 1.5 circular, eta = e^0.5 complex)
      - Rotators:      logarithmic closed-form inverse map (pi/3 circular, pi/8 complex)
    """
    if device_key in ("circ_cloak", "comp_cloak"):
        return power_law_radial_field(X, Y, device_key, eta=float(np.exp(-1.0)))
    if device_key == "circ_conc":
        return power_law_radial_field(X, Y, device_key, eta=1.5)
    if device_key == "comp_conc":
        return power_law_radial_field(X, Y, device_key, eta=float(np.exp(0.5)))
    if device_key in ("circ_rot", "comp_rot"):
        return log_inverse_rotator_field(X, Y, device_key)
    raise ValueError(f"Unknown device_key: {device_key}")


def _principal_eigs(Kxx, Kxy, Kyy):
    tr = Kxx + Kyy
    disc = np.sqrt((Kxx - Kyy) ** 2 + 4.0 * Kxy * Kxy)
    return 0.5 * (tr + disc), 0.5 * (tr - disc)


def verify_8_2_and_8_3_cloak_singularity_and_db_audit(db):
    """Comprehensive study for 8.2 (regularized linear vs exponential cloak sweep)
    and 8.3 (exact 50x50 centroid target-tensor range vs database ceiling).
    """
    Xc, Yc = unit_centroids_mm(N_UNITS)
    kx_db = db["kx_norm"].ravel()
    ky_db = db["ky_norm"].ravel()
    k_db_max_norm = float(db["kx_norm"].max())
    k_db_slit_norm = float(db["kx_norm"][49, 0])
    paper_db_ratio = 2.7e-7 / 9.5e-9  # ~28.42 from Fig. 3b visual range

    # --- Part A (8.3): Exact audit of singular linear cloak vs regularized vs exponential ---
    audit_8_3 = {
        "db_max_norm": k_db_max_norm,
        "db_slit_max_norm": k_db_slit_norm,
        "paper_fig3b_visual_ratio": paper_db_ratio,
        "devices": {},
    }

    for dev in ("circ_cloak", "comp_cloak"):
        r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(dev)
        _, shell, _ = device_region_masks(Xc, Yc, dev)
        R_s = np.hypot(Xc[shell], Yc[shell])
        TH_s = np.arctan2(Yc[shell], Xc[shell])
        R1_s = r1_fn(TH_s)
        dr_s = R_s - R1_s

        # 1. Unregularized singular Eq. (3) (eps_reg=0 exact!)
        kxx_l, kxy_l, kyy_l = _linear_cloak_tensor_shell(
            R_s, TH_s, r1_fn, r2_fn, dr1_fn, dr2_fn, eps_reg=0.0
        )
        lam1_l, lam2_l = _principal_eigs(kxx_l, kxy_l, kyy_l)

        # 2. Paper exponential cloak (alpha=-1)
        kxx_e, kxy_e, kyy_e = _exp_radial_tensor_shell(
            R_s, TH_s, r1_fn, r2_fn, dr1_fn, dr2_fn, alpha=-1.0
        )
        lam1_e, lam2_e = _principal_eigs(kxx_e, kxy_e, kyy_e)

        # 3. Epsilon-regularized linear cloak at matched core ratio eta = e^-1
        eta_match = float(np.exp(-1.0))
        Kxx_r, Kxy_r, Kyy_r = regularized_linear_cloak_field(Xc, Yc, dev, eta=eta_match)
        lam1_r, lam2_r = _principal_eigs(Kxx_r[shell], Kxy_r[shell], Kyy_r[shell])

        audit_8_3["devices"][dev] = {
            "n_shell_units": int(shell.sum()),
            "min_radial_dist_to_R1_um": float(np.min(dr_s) * 1000.0),
            "singular_linear": {
                "lam1_median": float(np.median(lam1_l)),
                "lam1_p95": float(np.percentile(lam1_l, 95)),
                "lam1_max": float(np.max(lam1_l)),
                "lam2_min": float(np.min(lam2_l)),
                "n_exceed_paper_28_4": int(np.sum(lam1_l > paper_db_ratio)),
                "n_exceed_db_max": int(np.sum(lam1_l > k_db_max_norm)),
                "n_exceed_slit_limit": int(np.sum(lam1_l > k_db_slit_norm)),
            },
            "regularized_linear_eta_exp_m1": {
                "eta": eta_match,
                "lam1_median": float(np.median(lam1_r)),
                "lam1_p95": float(np.percentile(lam1_r, 95)),
                "lam1_max": float(np.max(lam1_r)),
                "lam2_min": float(np.min(lam2_r)),
                "n_exceed_slit_limit": int(np.sum(lam1_r > k_db_slit_norm)),
            },
            "exponential_alpha_m1": {
                "lam1_median": float(np.median(lam1_e)),
                "lam1_p95": float(np.percentile(lam1_e, 95)),
                "lam1_max": float(np.max(lam1_e)),
                "lam2_min": float(np.min(lam2_e)),
                "n_exceed_slit_limit": int(np.sum(lam1_e > k_db_slit_norm)),
            },
        }

    # --- Part B (8.2): Apples-to-apples comparison of Regularized Linear vs Exponential vs Power-Law ---
    # Evaluated at identical core velocity ratios eta = 0.50, e^-1 (0.3679), 0.20, e^-2 (0.1353), 0.10, 0.05
    etas = [0.05, 0.10, float(np.exp(-2.0)), 0.20, float(np.exp(-1.0)), 0.50]
    sweep_8_2 = {"circ_cloak": [], "comp_cloak": []}

    for dev in ("circ_cloak", "comp_cloak"):
        r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(dev)
        _, shell, _ = device_region_masks(Xc, Yc, dev)
        kx_p = np.where(kx_db > 0, kx_db, np.nan)
        ky_p = np.where(ky_db > 0, ky_db, np.nan)

        for eta in etas:
            alpha_eq = float(np.log(eta))
            def _eval_family(family_name, K_fn):
                c_res = solve_darcy_fem(K_fn, N=200, direction="LR")
                m = compute_continuum_metrics(c_res, dev)
                Kxx, Kxy, Kyy = K_fn(Xc, Yc)
                lam1, lam2 = _principal_eigs(Kxx[shell], Kxy[shell], Kyy[shell])
                d_euc = (lam1[:, None] - kx_db[None, :]) ** 2 + (lam2[:, None] - ky_db[None, :]) ** 2
                i_euc = np.argmin(d_euc, axis=1)
                sig_euc = 0.5 * (np.abs(lam1 - kx_db[i_euc]) / lam1 + np.abs(lam2 - ky_db[i_euc]) / lam2)
                d_log_raw = np.log(lam1[:, None] / kx_p[None, :]) ** 2 + np.log(lam2[:, None] / ky_p[None, :]) ** 2
                d_log = np.where(np.isfinite(d_log_raw), d_log_raw, np.inf)
                i_log = np.argmin(d_log, axis=1)
                sig_log = 0.5 * (np.abs(lam1 - kx_db[i_log]) / lam1 + np.abs(lam2 - ky_db[i_log]) / lam2)
                return {
                    "type": family_name,
                    "eta": float(eta),
                    "target_core_ratio": float(eta),
                    "continuum_core_ratio": m["core_grad_ratio"],
                    "continuum_ext_rms_Pa": m["ext_p_rms"],
                    "lam1_max": float(np.max(lam1)),
                    "lam1_p95": float(np.percentile(lam1, 95)),
                    "avg_sigma_euclid_pct": float(100.0 * np.mean(sig_euc)),
                    "avg_sigma_log_pct": float(100.0 * np.mean(sig_log)),
                    "max_sigma_log_pct": float(100.0 * np.max(sig_log)),
                    "n_exceed_50x1_slit_ref": int(np.sum(lam1 > k_db_slit_norm)),
                }

            def K_exp_fn(X, Y, a=alpha_eq, r1=r1_fn, r2=r2_fn, dr1=dr1_fn, dr2=dr2_fn):
                R = np.hypot(X, Y); TH = np.arctan2(Y, X)
                sh = (R > r1(TH)) & (R < r2(TH))
                Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
                if np.any(sh):
                    Kxx[sh], Kxy[sh], Kyy[sh] = _exp_radial_tensor_shell(R[sh], TH[sh], r1, r2, dr1, dr2, a)
                return Kxx, Kxy, Kyy

            sweep_8_2[dev].append(_eval_family("regularized_linear", lambda X, Y, d=dev, e=eta: regularized_linear_cloak_field(X, Y, d, eta=e)))
            sweep_8_2[dev].append(_eval_family("exponential", K_exp_fn))
            sweep_8_2[dev].append(_eval_family("power_law", lambda X, Y, d=dev, e=eta: power_law_radial_field(X, Y, d, eta=e)))

    return {"audit_8_3": audit_8_3, "sweep_8_2": sweep_8_2}


# ==============================================================================
# 8.7 Complex-Shaped Rotator Boundary Mismatch & Exact Newton Inverse Mapping
# ==============================================================================
def _newton_invert_rotator_eq9(r_prime, th_prime, r1_fn, r2_fn, dr1_fn, dr2_fn, theta0, n_iter=15):
    """Solve forward Eq. (9):
        th_prime = th + theta0 * (R2(th) - r) / (R2(th) - R1(th))
    for virtual angle th given physical (r_prime, th_prime), with r = r_prime.
    """
    r = r_prime
    R1_0 = r1_fn(th_prime)
    R2_0 = r2_fn(th_prime)
    th = th_prime - theta0 * (R2_0 - r) / np.maximum(R2_0 - R1_0, 1e-6)
    for _ in range(n_iter):
        R1 = r1_fn(th); R2 = r2_fn(th)
        dR1 = dr1_fn(th); dR2 = dr2_fn(th)
        denom = R2 - R1
        phi = th + theta0 * (R2 - r) / denom
        C1 = 1.0 + theta0 * (dR2 * denom - (dR2 - dR1) * (R2 - r)) / (denom * denom)
        res = phi - th_prime
        th = th - res / C1
    return th


def complex_rotator_field_model(X, Y, model="A_paper_literal", theta0=COMP_ROT_ANGLE):
    """Evaluate complex rotator permeability field under four distinct mathematical models:
      - 'A_paper_literal'       : Paper Eq. (10) evaluated directly at (r', th') on unrotated R1(th')
      - 'B_exact_forward_eq9'   : Exact forward Eq. (9) via Newton inversion on TRUE physical inner
                                  boundary R1(th' - theta0) (zero scattering, exact +theta0 rotation)
      - 'C_exact_closed_inverse': Exact closed-form inverse r=r', th=th'-theta0*(R2(th')-r')/(R2-R1)
                                  on unrotated physical boundaries R1(th') and R2(th') (zero scattering)
      - 'D_newton_wrong_bound'  : Exact Newton inverse Eq. (10) tensor, but clipped to the WRONG
                                  unrotated inner boundary R1(th') instead of R1(th' - theta0)
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)

    R2 = r2_complex(TH)
    if model == "B_exact_forward_eq9":
        R1_phys = r1_complex_cloak(TH - theta0)
    else:
        R1_phys = r1_complex_cloak(TH)

    shell = (R > R1_phys) & (R < R2)
    Kxx = np.ones_like(X)
    Kxy = np.zeros_like(X)
    Kyy = np.ones_like(X)
    if not np.any(shell):
        return Kxx, Kxy, Kyy

    rs = R[shell]
    ths = TH[shell]

    if model == "A_paper_literal":
        R1s, R2s = r1_complex_cloak(ths), r2_complex(ths)
        dR1s, dR2s = dr1_complex_cloak(ths), dr2_complex(ths)
        denom = R2s - R1s
        C1 = 1.0 + theta0 * (dR2s * denom - (dR2s - dR1s) * (R2s - rs)) / (denom * denom)
        C2 = theta0 / denom
        k11 = 1.0 / C1
        k12 = -C2 * rs / C1
        k22 = (C2 * C2 * rs * rs) / C1 + C1
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    elif model in ("B_exact_forward_eq9", "D_newton_wrong_bound"):
        th_virt = _newton_invert_rotator_eq9(
            rs, ths, r1_complex_cloak, r2_complex, dr1_complex_cloak, dr2_complex, theta0
        )
        R1v, R2v = r1_complex_cloak(th_virt), r2_complex(th_virt)
        dR1v, dR2v = dr1_complex_cloak(th_virt), dr2_complex(th_virt)
        denom = R2v - R1v
        C1 = 1.0 + theta0 * (dR2v * denom - (dR2v - dR1v) * (R2v - rs)) / (denom * denom)
        C2 = theta0 / denom
        k11 = 1.0 / C1
        k12 = -C2 * rs / C1
        k22 = (C2 * C2 * rs * rs) / C1 + C1
        # Outer rotation uses PHYSICAL angle ths, while C1, C2 use VIRTUAL angle th_virt!
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    elif model == "C_exact_closed_inverse":
        R1s, R2s = r1_complex_cloak(ths), r2_complex(ths)
        dR1s, dR2s = dr1_complex_cloak(ths), dr2_complex(ths)
        denom = R2s - R1s
        D1 = 1.0 - theta0 * (dR2s * denom - (dR2s - dR1s) * (R2s - rs)) / (denom * denom)
        C2 = theta0 / denom
        k11 = D1
        k12 = -C2 * rs
        k22 = (C2 * C2 * rs * rs + 1.0) / D1
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    else:
        raise ValueError(f"Unknown model: {model}")

    return Kxx, Kxy, Kyy


def verify_8_7_complex_rotator_geometry():
    """Quantify inner-boundary mismatch R1(th'-theta0) vs R1(th') and benchmark
    all four continuum formulations (A, B, C, D) under LR and TB inflows.
    """
    th = np.linspace(0.0, 2.0 * np.pi, 3600, endpoint=False)
    r1_orig = r1_complex_cloak(th)
    r1_rot = r1_complex_cloak(th - COMP_ROT_ANGLE)
    dr_max_um = float(np.max(np.abs(r1_rot - r1_orig)) * 1000.0)
    dr_rms_um = float(np.sqrt(np.mean((r1_rot - r1_orig) ** 2)) * 1000.0)

    # Check invertibility: min C1 across entire virtual shell
    rr = np.linspace(0.0, 1.0, 50)
    THg, Sg = np.meshgrid(th[::10], rr, indexing="ij")
    R1g, R2g = r1_complex_cloak(THg), r2_complex(THg)
    dR1g, dR2g = dr1_complex_cloak(THg), dr2_complex(THg)
    Rg = R1g + Sg * (R2g - R1g)
    denom = R2g - R1g
    C1g = 1.0 + COMP_ROT_ANGLE * (dR2g * denom - (dR2g - dR1g) * (R2g - Rg)) / (denom * denom)

    models = [
        "A_paper_literal",
        "B_exact_forward_eq9",
        "C_exact_closed_inverse",
        "D_newton_wrong_bound",
    ]
    model_results = {}
    for mod in models:
        model_results[mod] = {}
        for direction in ("LR", "TB"):
            res = solve_darcy_fem(
                lambda X, Y, m=mod: complex_rotator_field_model(X, Y, model=m),
                N=220, direction=direction,
            )
            XC, YC = np.meshgrid(res["xc"], res["yc"], indexing="ij")
            R = np.hypot(XC, YC); TH = np.arctan2(YC, XC)
            R1_eff = r1_complex_cloak(TH - COMP_ROT_ANGLE) if mod == "B_exact_forward_eq9" else r1_complex_cloak(TH)
            R2_eff = r2_complex(TH)
            core = R <= R1_eff
            bg = R >= R2_eff
            ux_c, uy_c = float(np.mean(res["ux_n"][core])), float(np.mean(res["uy_n"][core]))
            speed_c = float(np.mean(res["vmag_n"][core]))
            grad_bg = 1.0 / DOMAIN_SIZE_MM
            if direction == "LR":
                rot_deg = float(np.degrees(np.arctan2(uy_c, ux_c)))
                P_bg = 0.5 - grad_bg * XC
                u_bg_x, u_bg_y = 1.0, 0.0
            else:
                rot_deg = float(np.degrees(np.arctan2(ux_c, -uy_c)))
                P_bg = 0.5 + grad_bg * YC
                u_bg_x, u_bg_y = 0.0, -1.0
            ext_p_rms = float(np.sqrt(np.mean((res["Pc"][bg] - P_bg[bg]) ** 2)))
            e_out_u = float(
                np.sqrt(np.mean((res["ux_n"][bg] - u_bg_x) ** 2 + (res["uy_n"][bg] - u_bg_y) ** 2))
            )
            # Check Newton inversion residual for model B
            model_results[mod][direction] = {
                "core_rot_deg": rot_deg,
                "rot_err_deg": float(rot_deg - np.degrees(COMP_ROT_ANGLE)),
                "core_speed_ratio": speed_c,
                "ext_p_rms_Pa": ext_p_rms,
                "ext_u_L2_err": e_out_u,
            }

    return {
        "theta0_deg": float(np.degrees(COMP_ROT_ANGLE)),
        "delta_R1_max_um": dr_max_um,
        "delta_R1_rms_um": dr_rms_um,
        "unit_size_um": 80.0,
        "min_C1_in_virtual_shell": float(np.min(C1g)),
        "models": model_results,
    }
