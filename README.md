# Complex-Shaped Hydrodynamic Metamaterials — Numerical Reproduction

Complete, self-contained Python numerical reproduction of all simulations, microstructure homogenization databases, and figures in:

> X. Zhu, W. Sha, X. Huang, Z. Zhou, W. Ma, H. Zhang, *"Design of complex-shaped hydrodynamic metamaterials based on functional unit assembly"*, **International Journal of Heat and Mass Transfer** 269 (2026) 129131.

## Fixed-lattice rotation study

The [derivation and numerical validation in Chinese](verification/LATTICE_COUPLING_ZH.md)
cover the weak-deformation scaling on square and hexagonal lattices, few-angle
permeability prediction and an inverse lookup test. The [figure](verification/figures/lattice_prediction.png)
and [archived results](verification/data/lattice_coupling_results.json) can be
viewed without rebuilding the databases.

The follow-up derives the coupling coefficients from the circular reference
cell with [first and second shape derivatives](verification/SHAPE_DERIVATIVE_ZH.md)
and checks the first derivative by [wall integration](verification/LATTICE_WALL_SHEAR_ZH.md).
The [six-device MF-DCO study](verification/LATTICE_MFDCO_ZH.md) compares seven
angular models on a common catalog and tests a mixed predictor on the full
V6 catalog. See the [case table](verification/data/lattice_mfdco_summary.csv)
and [both iterations of every layout](verification/data/lattice_mfdco_layouts.npz).

## Nonperiodic coupling between neighboring cells

The [complex rotator study](verification/ROTATOR_DIAGNOSIS_ZH.md) separates
changes in transformation parameters from changes in cell selection.
The [interface derivation](verification/NEIGHBOR_SCHUR_ZH.md) constructs two
arrays with identical periodic cell tensors and different effective transport.
See the [field error decomposition](verification/NEIGHBOR_BUDGET_ZH.md) and
[coupled MF-DCO benchmark](verification/NEIGHBOR_MFDCO_ZH.md) for the six
devices, the boundary-compatible rotator and instructions to rerun them.
The [comparison table](verification/data/neighbor_mfdco_summary.csv) and
[locked layouts](verification/data/neighbor_mfdco_layouts.npz) are available
without rebuilding the catalog.

## Reduced Stokes interfaces and matched boundaries

The [interface derivation](verification/PORT_OPERATOR_ZH.md) and
[fixed-layout benchmark](verification/PORT_BENCHMARK_ZH.md) test cached
cell operators with a small number of shared velocity modes. The
[paired three-start study](verification/PORT_MFDCO_ZH.md) compares
unconstrained and [first-order matched maps](verification/PORT_MAPS_ZH.md)
on six devices. It includes [discrete interface measurements](verification/PORT_INTERFACES_ZH.md),
[a device table](verification/data/port_mfdco_summary.csv) and a
[single-device design command](verification/deploy_port.py).

## Finite-thickness matching on the physical lattice

The [six-device study](verification/BAND_MFDCO_ZH.md) compares center sampling,
first-layer contact penalties and two-layer conservation under the same
three-start MF-DCO budget. It includes the [derivation](verification/BAND_RULE_ZH.md),
[independent strip tests](verification/BAND_LAMINATE_ZH.md), [column constraints](verification/BAND_CONSERVATION_ZH.md)
and [108 frozen-design results](verification/data/band_all_grids.csv) at
20, 25 and 30 Stokes grid cells per pitch. The complex-cloak analysis
separates [mapping and catalog errors](verification/BAND_DIAGNOSIS_ZH.md),
[whole-device region swaps](verification/BAND_SWAP_ZH.md) and
[six-mode adjoint contributions](verification/BAND_ADJOINT_ZH.md).
Use [the replay script](verification/replay_band.py) to check a stored response
or run one design.

## Cross-grid prediction and robust selection

The [cross-grid study](verification/GRID_MFDCO_ZH.md) tests the same 84
conservative layouts at M20, M25 and M30, with a separate M35 check of the
original and robust winners. See the [response transfer and regret bounds](verification/GRID_THEORY_ZH.md),
[complex cloak reversal](verification/GRID_REVERSAL_ZH.md),
[background sensitivity](verification/GRID_GEOMETRY_ZH.md),
[wall sampling](verification/GRID_ALIGNMENT_ZH.md), and
[trace residual analysis](verification/GRID_RESIDUAL_ZH.md).
The [candidate panel](verification/data/grid_panel.csv) and
[decision table](verification/data/grid_decisions.csv) distinguish full MAC
validation from the two M20 evaluations allowed during [design](verification/grid_design.py).

## Common wall sampling and adaptive MF-DCO

The [six-device benchmark](verification/LIMIT_MFDCO_ZH.md) compares two
candidate generation objectives using three starts and two M20 device
observations per strategy. It evaluates 152 distinct layouts on M20, M25
and M30 and tests subsets on M33, M35 and M40. See the
[mathematical derivation](verification/LIMIT_THEORY_ZH.md),
[wall stencils](verification/LIMIT_STENCIL_ZH.md),
[periodic cells and fitted finite elements](verification/LIMIT_CELL_ZH.md)
and [residual bounds](verification/LIMIT_RESIDUAL_ZH.md).
The [adaptive design](verification/limit_design.py) and
[residual stopping rule](verification/limit_guard.py) use the same
six-mode response model. Their [decision table](verification/data/limit_decisions.csv)
and [interval checks](verification/data/limit_guard_decisions.csv) distinguish
finite-grid performance from a conditional continuum prediction.

## Layout-dependent cross-grid response

The [layout derivative study](verification/TANGENT_MFDCO_ZH.md) examines
the round rotator and complex cloak regressions with
[locked-menu counterfactuals](verification/TANGENT_DIAGNOSIS_ZH.md).
It derives the [response derivative and sampling rule](verification/TANGENT_THEORY_ZH.md)
and tests finite changes in [local patches](verification/TANGENT_SCHUR_ZH.md)
and [full 50 × 50 arrays](verification/TANGENT_GLOBAL_ZH.md).
[Historical data](verification/TANGENT_TRANSFER_ZH.md) distinguish the accuracy
of a measured six-mode interaction from the accuracy of interpolating it.

The new [MF-DCO driver](verification/tangent_design.py) compares five generation
rules and three sampling policies under the same search, six-mode and full-device
budgets. The [decision table](verification/data/tangent_decisions.csv) and
[summary](verification/data/tangent_summary.json) cover six devices with free
and matched boundaries. Use the [geometry exporter](verification/tangent_export.py)
to inspect any finalist without rebuilding the solvers.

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
    ├── study_v5.py          # V5 parsimony (3/4/5/6-param), h_min>=8um, MF-DCO Darcy+EM feedback, 3x3 non-periodic Stokes, complex
    ├── plot_verification.py # Publication figures Fig. V1 – Fig. V6 (V1 baseline)
    ├── plot_v2.py           # Publication figures Fig. V7 – Fig. V9 (V2 high-fidelity)
    ├── plot_v3.py           # Publication figures Fig. V10 – Fig. V12 (V3 extended DB & co-design)
    ├── plot_v4.py           # Publication figures Fig. V13 – Fig. V15 (V4 boundary-aware & active compensation)
    ├── plot_v5.py           # Publication figures Fig. V16 – Fig. V18 (V5 parsimony, MF-DCO & 3x3 homogenization)
    ├── run_verification.py  # End-to-end V1 verification driver
    ├── run_v2.py            # End-to-end V2 verification driver
    ├── run_v3.py            # End-to-end V3 extended-DB & co-design driver
    ├── run_v4.py            # End-to-end V4 discretization-aware M20/M25 EM driver
    ├── run_v5.py            # End-to-end V5 manufacturing-constrained & multi-fidelity M20/M25 EM driver
    ├── REPORT.md            # Detailed quantitative report (V1–V5)
    ├── data/                # V1–V5 periodic Stokes DBs & verification JSON archives
    └── figures/             # figV1–figV18 PNGs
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
