"""Polar shape curves R1(theta), R2(theta), R3(theta) and analytical derivatives
for circular and complex-shaped hydrodynamic metamaterials (Section 2, Eqs. 11-12).

All lengths are in millimeters (mm) unless otherwise noted.
Domain: [-2, 2] x [-2, 2] mm (4 mm x 4 mm square), discretized into 50 x 50
functional units of side length 0.08 mm (80 um).
"""

import numpy as np

# Physical & geometric constants from Section 2 and Section 3
DOMAIN_SIZE_MM = 4.0
N_UNITS = 50
UNIT_SIZE_MM = DOMAIN_SIZE_MM / N_UNITS  # 0.08 mm = 80 um
BG_PILLAR_N = 28                         # 28/50 * 80 um = 44.8 um
MU_WATER = 1.0e-3                        # Pa*s
KAPPA_0 = 9.5e-9                         # m^2 (in homogenization reference scale)
DP_APPLIED = 1.0                         # Pa (P_max = 1 Pa, P_min = 0 Pa)

# Circular device radii (mm)
CIRC_R1 = 0.7
CIRC_R2 = 1.5
CIRC_R3 = 1.0
CIRC_ROT_ANGLE = np.pi / 3.0             # 60 deg
COMP_ROT_ANGLE = np.pi / 8.0             # 22.5 deg


def r1_circular(theta):
    return np.full_like(np.asarray(theta, dtype=float), CIRC_R1)


def dr1_circular(theta):
    return np.zeros_like(np.asarray(theta, dtype=float))


def r2_circular(theta):
    return np.full_like(np.asarray(theta, dtype=float), CIRC_R2)


def dr2_circular(theta):
    return np.zeros_like(np.asarray(theta, dtype=float))


def r3_circular(theta):
    return np.full_like(np.asarray(theta, dtype=float), CIRC_R3)


def dr3_circular(theta):
    return np.zeros_like(np.asarray(theta, dtype=float))


# Complex-shaped cloak and rotator curves — Eq. (11)
def r1_complex_cloak(theta):
    th = np.asarray(theta, dtype=float)
    return 0.4 * (17.0 + 2.0 * np.cos(th) + np.sin(2.0 * th) - 2.0 * np.sin(3.0 * th)) / 12.0


def dr1_complex_cloak(theta):
    th = np.asarray(theta, dtype=float)
    return 0.4 * (-2.0 * np.sin(th) + 2.0 * np.cos(2.0 * th) - 6.0 * np.cos(3.0 * th)) / 12.0


def r2_complex(theta):
    th = np.asarray(theta, dtype=float)
    return 0.4 * (15.0 + np.sin(th) - np.sin(2.0 * th) + 2.0 * np.cos(5.0 * th)) / 4.8


def dr2_complex(theta):
    th = np.asarray(theta, dtype=float)
    return 0.4 * (np.cos(th) - 2.0 * np.cos(2.0 * th) - 10.0 * np.sin(5.0 * th)) / 4.8


# Complex-shaped concentrator curves — Eq. (12)
def r1_complex_conc(theta):
    th = np.asarray(theta, dtype=float)
    return 0.3 * (17.0 + 2.0 * np.cos(th) + np.sin(2.0 * th) - 2.0 * np.sin(3.0 * th)) / 12.0


def dr1_complex_conc(theta):
    th = np.asarray(theta, dtype=float)
    return 0.3 * (-2.0 * np.sin(th) + 2.0 * np.cos(2.0 * th) - 6.0 * np.cos(3.0 * th)) / 12.0


def r3_complex_conc(theta):
    th = np.asarray(theta, dtype=float)
    return 0.45 * (17.0 + 2.0 * np.cos(th) + np.sin(2.0 * th) - 2.0 * np.sin(3.0 * th)) / 12.0


def dr3_complex_conc(theta):
    th = np.asarray(theta, dtype=float)
    return 0.45 * (-2.0 * np.sin(th) + 2.0 * np.cos(2.0 * th) - 6.0 * np.cos(3.0 * th)) / 12.0


def unit_centroids_mm(n_units=N_UNITS, domain_size=DOMAIN_SIZE_MM):
    """Return 2D grids (X, Y) of the 50 x 50 functional unit centroids in [-2, 2]^2 mm."""
    h = domain_size / n_units
    c = np.linspace(-0.5 * domain_size + 0.5 * h, 0.5 * domain_size - 0.5 * h, n_units)
    return np.meshgrid(c, c, indexing="ij")


def get_device_boundaries(device_key):
    """Return (r1_fn, r2_fn, dr1_fn, dr2_fn) for a device key."""
    if device_key in ("circ_cloak", "circ_conc", "circ_rot"):
        return r1_circular, r2_circular, dr1_circular, dr2_circular
    if device_key in ("comp_cloak", "comp_rot"):
        return r1_complex_cloak, r2_complex, dr1_complex_cloak, dr2_complex
    if device_key == "comp_conc":
        return r1_complex_conc, r2_complex, dr1_complex_conc, dr2_complex
    raise ValueError(f"Unknown device_key: {device_key}")


def device_region_masks(X, Y, device_key):
    """Return boolean masks (core_mask, shell_mask, bg_mask) on grid (X, Y)."""
    r1_fn, r2_fn, _, _ = get_device_boundaries(device_key)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)
    R1 = r1_fn(TH)
    R2 = r2_fn(TH)
    core = R <= R1
    shell = (R > R1) & (R < R2)
    bg = R >= R2
    return core, shell, bg
