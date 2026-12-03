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
    ├── study_capstone_paper_vs_current.py # Capstone All-6-Devices M20 benchmark (Paper Gen 0 vs Current Final >=8 um)
    ├── plot_capstone_paper_vs_current.py  # Figure generator for figV30–figV33
    ├── run_capstone_paper_vs_current.py   # End-to-end cached runner for Capstone All-6-Devices comparison
    ├── study_paper_cases_comparison.py    # 1-to-1 Paper Cases Comparison (Figs. 3, 4, 5, 6 & 7: 3 units + 9 flow cases)
    ├── plot_paper_cases_comparison.py     # Figure generator for figV34–figV37 (exact paper BCs & obs lines)
    ├── run_paper_cases_comparison.py      # End-to-end cached runner for 1-to-1 Paper Cases Comparison
    ├── study_reviewer_defense.py          # Reviewer-Defense R1 (all-6 M25 1250x1250 convergence) & R2 (±0.5/±1.0 um SDF tolerance)
    ├── run_reviewer_defense.py            # End-to-end cached runner & figV38 generator for R1 & R2
    ├── study_five_member_integration.py   # 5-Member independent exploration (S1–S5, dense S2+S3) -> 5-Member simultaneous integration
    ├── plot_five_member_integration.py    # Figure generator for figV39–figV41 (3D synergy, all-6 M20 EM & 2x6 CAD showcase)
    ├── run_five_member_integration.py     # End-to-end cached runner for 5-member exploration & integration study
    ├── study_3d_brinkman_and_inertia.py   # Track A: 2.5D Hele-Shaw Brinkman (H=30..inf) & finite-Re steady Navier-Stokes
    ├── plot_3d_brinkman_and_inertia.py    # Figure generator for figV42 (Brinkman chip-depth transfer & Re=0..10 inertia)
    ├── run_3d_brinkman_and_inertia.py     # End-to-end cached runner for Track A
    ├── study_layer3_and_lattice_breakthrough.py # Track B: TOMAS Layer-3 adjoint 9D opt (B1) + 2-Louver vs Hex D6 lattice (B2)
    ├── plot_layer3_and_lattice.py         # Figure generator for figV43 (D4 vs D6 symmetry law, Layer-3 & M20 EM)
    ├── plot_lattice_geometry_showcase.py  # High-res geometry, exact periodic Stokes flow & full-shell showcase (figV45a/b)
    ├── run_layer3_and_lattice.py          # End-to-end cached runner for Track B
    ├── study_nonperiodic_gnn_surrogate.py # Track C: 1,380 3x3 supercells + exact D4-equivariant residual surrogate & R1/R2 tuning
    ├── plot_nonperiodic_gnn_surrogate.py  # Figure generator for figV44 (3x3 coupling accuracy & M20 interface tuning)
    ├── run_nonperiodic_gnn_surrogate.py   # End-to-end cached runner for Track C
    ├── REPORT.md               # Detailed quantitative report (V1–V6, 5-Member Integration, Reviewer Defense & Tracks A/B/C/E)
    ├── data/                   # V1–V6, S1–S5, 2-Louver, Hex-D6, 3x3 supercell DBs & verification JSON archives
    └── figures/                # figV1–figV45b PNGs
└── paper/                      # Nature Communications submission pipeline
    ├── __init__.py
    ├── nature_style.py         # Nature Communications 180 mm vector/600 DPI Arial TrueType styling & panel helpers
    ├── build_nature_figures.py # Generates pure submission-grade Fig1–Fig6 (.pdf local + .png 600 DPI)
    ├── build_device_gallery.py # Generates complete 50x50 CAD blueprints, binary photomasks & 5x zooms (FigS1–S3 + 6 standalone)
    ├── generate_latex_tables.py # Automated JSON -> booktabs LaTeX table generator (Tables 1–2 & S1–S4)
    ├── manuscript.tex          # Complete submission-ready English Nature Communications manuscript
    ├── supplementary.tex       # Complete English Supplementary Information (Notes S1–S8, Tables S1–S4, Figs S1–S3)
    ├── references.bib          # 23 DOI-verified BibTeX citations
    ├── tables/                 # Auto-generated booktabs LaTeX tables (table1–2, tableS1–S4)
    └── figures/                # Fig1–Fig6, FigS1–FigS3 & devices/device_01..06 (PNG tracked; local vector PDFs gitignored)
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


## Capstone System-Level Upgrade vs. Original Paper (`v6-tomas-supershapes`, All 6 Devices, `1000×1000` $M_{20}$ Stokes EM)

Evaluated head-to-head via `python -m verification.run_capstone_paper_vs_current` (`figV30`–`figV33`), combining fixed-lattice full-tensor homogenization, exact globally invertible coordinate maps, our unified `100,741`-entry strict `8.0 μm` multi-family super-shape + Active-Gielis-9D library, and 2-pass full-matrix MF-DCO:

| Device (Target) | Paper Gen 0 $L$ (`E / J`) | **Current Final $L$ (`E / J`)** | **Combined $L$ Δ** | Paper Core → **Current Core** | Strict Dual `≥8 μm` (`h / g`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circular Cloak (`g=0.368`) | `0.2772` (`0.141 / 0.239`) | **`0.0388`** (`0.039 / 0.004`) | **`-86.0%`** | `0.607` → **`0.372`** (`1.1%` err) | `8.0 / 10.0 μm ✓` |
| Circular Conc. (`g=1.500`) | `0.2595` (`0.124 / 0.228`) | **`0.0332`** (`0.033 / 0.004`) | **`-87.2%`** | `1.272` → **`1.496`** (`0.3%` err) | `8.0 / 16.3 μm ✓` |
| Circular 60° Rot (`+60°`) | `0.5175` (`0.207 / 0.474`) | **`0.1329`** (`0.108 / 0.078`) | **`-74.3%`** | `+31.7° / 0.87` → **`+55.6° / 0.98`** | `8.0 / 8.1 μm ✓` |
| Complex Cloak (`g=0.368`) | `0.2936` (`0.095 / 0.278`) | **`0.0360`** (`0.035 / 0.007`) | **`-87.7%`** | `0.628` → **`0.369`** (`0.2%` err) | `8.0 / 8.3 μm ✓` |
| Complex Conc. (`g=1.649`) | `0.3371` (`0.085 / 0.326`) | **`0.0294`** (`0.028 / 0.009`) | **`-91.3%`** | `1.341` → **`1.645`** (`0.2%` err) | `8.0 / 15.2 μm ✓` |
| Complex 22.5° Rot (`+22.5°`) | `0.1869` (`0.095 / 0.161`) | **`0.0215`** (`0.022 / 0.001`) | **`-88.5%`** | `+13.7° / 0.96` → **`+22.51° / 1.00`** | `8.0 / 10.3 μm ✓` |
| **6-Device Mean** | `0.3120` (`0.124 / 0.284`) | **`0.0486`** (`0.044 / 0.017`) | **`-84.4%`** | **Gain Err `31.2% → 0.57%`** | **`6/6` Pass, `0` ovlp** |
