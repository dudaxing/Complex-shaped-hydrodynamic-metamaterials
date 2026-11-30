# Complex-Shaped Hydrodynamic Metamaterials — Numerical Reproduction

Complete, self-contained Python numerical reproduction of all simulations, microstructure homogenization databases, and figures in:

> X. Zhu, W. Sha, X. Huang, Z. Zhou, W. Ma, H. Zhang, *"Design of complex-shaped hydrodynamic metamaterials based on functional unit assembly"*, **International Journal of Heat and Mass Transfer** 269 (2026) 129131.

## Repository Structure

```text
.
├── README.md
├── AGENTS.md
├── .gitignore
├── reproduction/
│   ├── __init__.py
│   ├── geometry.py          # Polar boundaries R1(θ), R2(θ), R3(θ) (Eqs. 11–12)
│   ├── transforms.py        # Coordinate-transformation permeability tensors (all 6 devices)
│   ├── homogenization.py    # 50×50 2D periodic Stokes database (2,500 units) & unit matching
│   ├── continuum_solver.py  # 2D anisotropic Darcy Q1 FEM solver (Figs. 2, 4a–c, 5m–o, 7d–f, j–l)
│   ├── em_solver.py         # Full-domain 1000×1000 2D Stokes MAC cut-cell solver (Figs. 4, 5, 7)
│   ├── plotting.py          # Publication-quality reproduction of Figs. 1(g) and 2–7
│   ├── run_all.py           # End-to-end driver script
│   ├── README.md            # Detailed technical notes & findings
│   ├── data/
│   │   ├── stokes_database_50x50.npz   # Cached 2,500-entry periodic Stokes homogenization DB
│   │   └── summary_metrics.json        # Machine-readable quantitative benchmark results
│   └── figures/
│       ├── fig1g_cloak_schematic.png
│       ├── fig2_continuum_simulations.png
│       ├── fig3_database_and_errors.png
│       ├── fig4_functional_unit_validation.png
│       ├── fig5_circular_metadevices.png
│       ├── fig6_complex_structures.png
│       └── fig7_complex_omnidirectional.png
└── verification/
    ├── __init__.py
    ├── study_theory.py      # 8.1 Eq.(5) typo, 8.2 regularization vs exp, 8.3 DB audit, 8.7 rotator boundary
    ├── study_microscale.py  # 8.4–8.5 scale & pillar convergence, 8.6 3D K_true(w,h,θ) DB, 8.8 SPD metric
    ├── study_macro.py       # 8.9 6-metric Fig.4 & Brinkman, 8.6+8.8 EM upgrade, 8.10 360° omnidirectional
    ├── study_v2.py          # V2 audit: P0-2 mtype=11 check, 4-way ablation, xi_max(psi), 2-basis 1000×1000 EM
    ├── study_v3.py          # V3 realizability expansion: extended rectangle DB, 1000/1250 EM, tau-Pareto, 4-theta'
    ├── study_v4.py          # V4 discretization-aware co-design: FD Jacobian tests, (A,B,C) interface maps, h_min, active comp
    ├── study_v5.py             # V5 parsimony (3/4/5/6-param), h_min>=8um, MF-DCO Darcy+EM feedback, 3x3 non-periodic Stokes, complex
    ├── study_v6_tomas_micro.py # V6-B TOMAS Layer-1 S0-S5 full-tensor Stokes DB, N=150 audit, 3x3 compatibility & Matrix-Log SPD surrogate
    ├── study_v6_tomas_macro.py # Dual-Track V6-A (Rect) vs V6-B (Hybrid TOMAS) 7D helical & 5D angle-precomp M20/M25 EM + Layer-2 gate
    ├── plot_verification.py    # Publication figures Fig. V1 – Fig. V6 (V1 baseline)
    ├── plot_v2.py              # Publication figures Fig. V7 – Fig. V9 (V2 high-fidelity)
    ├── plot_v3.py              # Publication figures Fig. V10 – Fig. V12 (V3 extended DB & co-design)
    ├── plot_v4.py              # Publication figures Fig. V13 – Fig. V15 (V4 boundary-aware & active compensation)
    ├── plot_v5.py              # Publication figures Fig. V16 – Fig. V18 (V5 parsimony, MF-DCO & 3x3 homogenization)
    ├── plot_v6_tomas.py        # Publication figures Fig. V19 – Fig. V21 (V6-A/B TOMAS envelopes, neighborhood & M25 EM)
    ├── run_verification.py     # End-to-end V1 verification driver
    ├── run_v2.py               # End-to-end V2 verification driver
    ├── run_v3.py               # End-to-end V3 extended-DB & co-design driver
    ├── run_v4.py               # End-to-end V4 discretization-aware M20/M25 EM driver
    ├── run_v5.py               # End-to-end V5 manufacturing-constrained & multi-fidelity M20/M25 EM driver
    ├── run_v6_tomas.py         # End-to-end Dual-Track V6-A & V6-B TOMAS Layer-1 M20/M25 EM driver
    ├── study_ellipse_reachability.py # Comprehensive Ellipse-Only vs. Original Paper 3D reachability suite (E1–E6)
    ├── plot_ellipse_reachability.py  # Figure generator for figV22–figV24
    ├── run_ellipse_reachability.py   # End-to-end cached runner for Ellipse-Only vs. Original Paper study
    ├── study_four_family_reachability.py # 4-Family reachability suite: Paper Rect vs. S1 Ell vs. S4 Fish vs. S5 Gielis (F1–F6)
    ├── plot_four_family_reachability.py  # Figure generator for figV25–figV27
    ├── run_four_family_reachability.py   # End-to-end cached runner for 4-Family study
    ├── study_gielis_active_explorer.py   # Gielis-9D Matrix-Log SPD Ensemble + Active Learning + Parallel CMA-ES
    ├── plot_gielis_active_explorer.py    # Figure generator for figV28–figV29
    ├── run_gielis_active_explorer.py     # End-to-end cached runner for Gielis-9D active discovery
    ├── REPORT.md               # Detailed quantitative report (V1–V6 TOMAS, Ellipse, 4-Family & Gielis-9D Active)
    ├── data/                   # V1–V6 periodic Stokes DBs & verification JSON archives
    └── figures/                # figV1–figV29 PNGs
```

## Quick Start

Install dependencies (`numpy`, `scipy`, `matplotlib`, `pypardiso`) and run from the repository root:

```bash
python -m reproduction.run_all
```

The pipeline reproduces:
1. **2D Periodic Stokes Homogenization Database** ($50 \times 50 = 2500$ rectangular microstructures) and permeability coverage (**Fig. 3b**).
2. **Functional Unit Matching & Error Analysis** for all 6 devices (**Fig. 3c–d**, **Fig. 1g**).
3. **Functional Unit Validation** ($\kappa_1, \kappa_2, \kappa_3$, Continuum Darcy vs. $50 \times 50$ EM Stokes — **Fig. 4**).
4. **Continuum Darcy FEM & Full-Domain EM Stokes** ($1000 \times 1000$ MAC cut-cell grid, ~2M DOFs, relative residual $\sim 10^{-10}$) for all 9 flow cases (**Figs. 2, 5, 6, 7**).

## Key Quantitative Benchmarks

| Device | Avg Unit Error $\sigma$ (Euclid / Rel-Opt / Paper) | Continuum Core Ratio / Rot (Paper) | EM Core Grad Ratio / Rot | Paper Perf Err (Paper) |
| :--- | :---: | :---: | :---: | :---: |
| Circular Cloak (L→R) | 3.49% / 3.34% / 3.56% | `0.371` (`0.368`) | `0.594` (paper `0.578`) | `22.3%` (`20.98%`) |
| Circular Concentrator (L→R) | 3.62% / 3.25% / 3.71% | `1.497` (`1.498`) | `1.305` (paper `1.373`) | `19.3%` (`12.43%`) |
| Circular Rotator (L→R) | 7.37% / 3.61% / 6.43% | `+59.8°` (`60°`) | `+33.8°` (`+34.4°` at $M_{\text{cell}}=30$) | — |
| Complex Cloak (L→R / T→B) | 3.56% / 3.30% / 3.63% | `0.372` / `0.371` | `0.622` / `0.619` | `25.0%` / `24.7%` |
| Complex Concentrator (L→R / T→B) | 3.41% / 3.24% / 3.50% | `1.642` / `1.642` | `1.392` / `1.394` | `25.0%` / `24.9%` |
| Complex Rotator (L→R / T→B) | 3.42% / 3.27% / 3.35% | `+23.4°` / `+23.4°` | `+14.9°` / `+14.2°` | — |

For detailed numerical and physical notes (including the non-singular exponential radial coordinate transformation verified against $\kappa_1, \kappa_2, \kappa_3$ to $\le 6 \times 10^{-5}$, the `match_metric` option in `homogenization.py`, and $M_{\text{cell}}=20\text{ vs }30$ grid convergence), see [`reproduction/README.md`](reproduction/README.md) and [`reproduction/data/summary_metrics.json`](reproduction/data/summary_metrics.json).
