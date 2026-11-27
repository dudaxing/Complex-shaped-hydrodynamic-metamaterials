# Numerical Reproduction — Xinyu Zhu et al. (2026)

Complete numerical reproduction of all numerical examples and figures in:

> X. Zhu, W. Sha, X. Huang, Z. Zhou, W. Ma, H. Zhang, *"Design of complex-shaped hydrodynamic metamaterials based on functional unit assembly"*, **International Journal of Heat and Mass Transfer** 269 (2026) 129131.

## Repository Structure

```text
reproduction/
├── __init__.py
├── geometry.py          # Polar boundary curves R1(theta), R2(theta), R3(theta) (Eqs. 11–12)
├── transforms.py        # Coordinate-transformation permeability tensors for all 6 devices
├── homogenization.py    # 50x50 2D periodic Stokes homogenization (2500 basic units) & matching
├── continuum_solver.py  # 2D anisotropic Darcy Q1 FEM solver (Figs. 2, 4a-c, 5m-o, 7d-f, j-l)
├── em_solver.py         # Full-domain 2D Stokes MAC cut-cell solver (Figs. 4g-i, 5g-l, 7a-c, g-i)
├── plotting.py          # Publication-quality reproduction of Figs. 1(g), 2, 3, 4, 5, 6, 7
├── run_all.py           # End-to-end reproducible driver script
├── data/
│   ├── stokes_database_50x50.npz   # Cached 2500-entry Stokes homogenization database
│   └── summary_metrics.json        # Machine-readable quantitative verification table
└── figures/
    ├── fig1g_cloak_schematic.png
    ├── fig2_continuum_simulations.png
    ├── fig3_database_and_errors.png
    ├── fig4_functional_unit_validation.png
    ├── fig5_circular_metadevices.png
    ├── fig6_complex_structures.png
    └── fig7_complex_omnidirectional.png
```

## How to Run

From the workspace root directory:

```bash
python -m reproduction.run_all
```

Dependencies: `numpy`, `scipy`, `matplotlib`, `pypardiso` (Intel MKL PARDISO direct sparse solver).
On a 16+ core machine, the full pipeline (including building the 2500-microstructure Stokes database from scratch, 12 continuum Darcy FEM simulations, 12 full-domain $1000\times 1000$ 2D Stokes Effective Medium simulations, and rendering all 7 figures) completes in under 2 minutes.

## Key Technical Notes & Verification Findings

1. **Non-singular Radial Coordinate Transformation (Cloaks & Concentrators):**
   - Literal linear cloak Eq. (3) is singular ($\kappa_{\theta\theta} \to \infty$ as $r' \to R_1$), which yields matching errors $>1200\%$ and zero core gradient.
   - Cross-checking against the three published cloak unit tensors $\kappa_1, \kappa_2, \kappa_3$ (Section 3.1 / Fig. 4), the continuum core pressure-gradient ratios ($0.368 = e^{-1}$ for the circular cloak, $1.498 \approx 1.5$ for the circular concentrator), all six permeability colorbars (Figs. 5a–c, 6a–c), and all six pixel-wise error maps (Fig. 3c–d) uniquely identifies the non-singular exponential radial map:
     $$r(r', \theta') = r' \exp\!\left(\alpha \frac{R_1(\theta') R_2(\theta')}{R_2(\theta') - R_1(\theta')} \left(\frac{1}{r'} - \frac{1}{R_2(\theta')}\right)\right), \quad \theta = \theta'$$
     with $\alpha = -1.0$ (circular & complex cloaks), $\alpha = \ln(1.5)$ (circular concentrator), and $\alpha = +0.5$ (complex concentrator). This reproduces all 9 entries of $\kappa_1, \kappa_2, \kappa_3$ to 4 decimal places ($\le 6\times 10^{-5}$ error) and matches all 6 pixel error maps in Fig. 3(c–d).
   - Both `mode="paper"` (default) and `mode="linear"` (literal Eqs. 3, 6–8) are implemented in `transforms.py`.

2. **Microstructure Homogenization, Scale Invariance & Matching Criterion:**
   - The 2500 basic rectangular microstructures ($n_x, n_y \in \{1,\dots,50\}$ on a $50\times 50$ mesh) are homogenized via periodic 2D Stokes flow. The background square micropillar ($44.8\text{ }\mu\text{m} / 80\text{ }\mu\text{m} = 28/50$) serves as the dimensionless reference $\kappa_0$, so $\boldsymbol{\kappa}'/\kappa_0$ is strictly scale-invariant across both Darcy and Stokes flow.
   - `match_single_tensor` and `design_device_units` default to `match_metric="euclidean"` (matching paper Section 3.1 $\varepsilon = \sqrt{(\kappa'_x-\kappa_x)^2 + (\kappa'_y-\kappa_y)^2}$ and Fig. 3c–d), and also support `match_metric="relative"` (directly minimizing $\sigma$, which halves circular rotator unit error from `7.37%` to `3.61%`) and `match_metric="log"`.

3. **Full-Domain Effective Medium (EM) Stokes Solver & Verification Details:**
   - Resolves all $50\times 50 = 2500$ rotated rectangular micropillars on a $1000\times 1000$ MAC grid ($20\times 20$ cells per $80\text{ }\mu\text{m}$ functional unit, $\sim 1.9\text{M}$–$2.2\text{M}$ DOFs) using exact analytical signed-distance cut-cell walls (`_cutcell_alpha` guards non-crossing deactivated neighbor links $d_1 \ge 0$) and symmetric indefinite PARDISO (`mtype=-2`), achieving $\sim 10^{-10}$ linear residuals. Grid refinement to $M_{\text{cell}}=30$ ($1500\times 1500$, $4.94\text{M}$ DOFs) confirms grid convergence (circular rotator deflection `+33.8°` $\to$ `+34.4°`).
   - Streamlines in both continuum and EM plots are rendered as contours of the exact 2D mass-conserving streamfunction $\psi$.
   - Observation lines strictly match paper orientation (including bottom-to-top $y: -2\to+2\text{ mm}$ for L→R rotators in Figs. 5o & 7f, and top-to-bottom $y: +2\to-2\text{ mm}$ for T→B cloaks/concentrators in Figs. 7j–k). `summary_metrics.json` records both the paper's absolute gradient-ratio difference (`paper_perf_error_pct`) and relative difference (`relative_perf_diff_pct`).
