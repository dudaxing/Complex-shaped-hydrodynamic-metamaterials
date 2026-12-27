# Complex-Shaped Hydrodynamic Metamaterials

Reproducible numerical modeling, reduced-order Stokes interface condensation (**R6**), cross-grid minimax design, and computable residual-bound verification for complex-shaped 2D hydrodynamic metamaterials—building upon and systematically auditing:

> X. Zhu, W. Sha, X. Huang, Z. Zhou, W. Ma, H. Zhang, *"Design of complex-shaped hydrodynamic metamaterials based on functional unit assembly"*, **International Journal of Heat and Mass Transfer** 269 (2026) 129131.

> **Publication & Reviewer Navigation**: See [`PAPER_GUIDE_ZH.md`](PAPER_GUIDE_ZH.md) for the complete Chinese guide dividing the repository into **Paper Mainline (Core)** vs. **Supplementary Information (SI)**, physical scope boundaries, and the 3-tier reproducibility protocol.

---

## Three-dimensional short-pillar checks and joint lid design

The [six-device study](verification/LID_ZH.md) compares three MF-DCO generators under common budget ceilings and tests 14 height and clearance combinations for each promoted cross-section. [Periodic cells](verification/LID_LOCAL_ZH.md) and [open-boundary arrays](verification/LID_FULL_ZH.md) show why fixed-lid exclusion results depend on the assumed gap model. [Independent refinements](verification/LID_LIMIT_ZH.md) find a reversal of the previous rotator's angle test. The [derivation](verification/LID_METHOD_ZH.md), [Pareto summary](verification/data/lid_summary.csv), [costs](verification/data/lid_policy.csv) and [selected research configurations](verification/data/lid_accepted.csv) distinguish discrete feasibility from physical validation. The paper and CAD layouts are unchanged.

## Signed response and four-grid feasibility recovery

The [six-device comparison](verification/RESTORE_ZH.md) evaluates two MF-DCO generators at equal budget caps. A two-cell edit restores the complex rotator's nominal angle at M50 and M60 and passes the full 146-point check. The [complex concentrator](verification/RESTORE_GAIN_GAP_ZH.md) and [circular concentrator](verification/RESTORE_CIRCULAR_ZH.md) have incompatible M60 constraints under the specified fixed-lid model and design assumptions. See the [derivation and stopping guarantee](verification/RESTORE_METHOD_ZH.md), [signed angle analysis](verification/RESTORE_ANGLE_ZH.md), [gain reversals](verification/RESTORE_GAIN_ZH.md), [R6 checks](verification/RESTORE_OPERATOR_ZH.md), [Pareto results](verification/data/restore_summary.csv), [cost comparisons](verification/data/restore_repeated.csv), and [four research layouts](verification/data/restore_accepted.npz). The study covers 57 cases at each of M30 and M40 and 16 at each of M50 and M60. Paper layouts and CAD remain unchanged.

## Risk-limited stopping and spatial manufacturing response

The [six-device study](verification/STOP_ZH.md) compares ten verification policies against [direct MAC observations](verification/data/stop_points.csv) for all 42 layouts, both meshes and 57 manufacturing cases. The [stopping proof](verification/STOP_METHOD_ZH.md) bounds decision error over randomized query orders on that finite panel. It also gives separate deterministic conditions for the winner and the Pareto sets. See the [saturation analysis](verification/STOP_HISTORY_ZH.md), [spatial response model](verification/STOP_SPATIAL_ZH.md), [independent M50 and M60 challenges](verification/STOP_HIGH_ZH.md), [policy costs](verification/data/stop_decisions.csv) and [verified research layouts](verification/data/stop_verified.npz). The probability bound concerns selection on the specified numerical panel. **All seven complex rotator layouts fail the nominal angle comparison against the matched fabrication reference at M50 and M60.** The [signed angle audit](verification/data/stop_rotation.csv) separates this finding from the coarse-grid decision. Manufacturing yield and continuum accuracy remain open. Published paper and CAD layouts are unchanged.

## Active whole-device verification under uncertainty

The [active verification study](verification/ACTIVE_ZH.md) traces two different [error mechanisms](verification/ACTIVE_MECH_ZH.md) and compares five allocation policies with common MF-DCO proposals and matched mesh budgets. The [derivation and protocol](verification/ACTIVE_METHOD_ZH.md) separate empirical uncertainty from conditional error bounds. See the [masked historical benchmark](verification/ACTIVE_BENCH_ZH.md), [MAC backend](verification/ACTIVE_MAC_ZH.md), [locked decisions](verification/data/active_locked.npz), [evaluation on shared evidence](verification/data/active_comparison.csv) and [post-audit layouts](verification/data/active_updated.npz). Unmeasured conditions in the updated panel still rely on R6 predictions. The published paper and CAD layouts remain unchanged.

## Adaptive manufacturing allowances and finite layout updates

The [new six-device study](verification/RESERVE_ZH.md) checks [why the earlier zero-allowance search survived more scenarios](verification/RESERVE_ZERO_ZH.md) and tests [single and joint finite cell substitutions](verification/RESERVE_BLOCK_ZH.md). The [derivation and replication protocol](verification/RESERVE_METHOD_ZH.md) separates a physical design allowance from empirically estimated prediction error. The [initial predictions](verification/data/reserve_matched.csv) and [updated panel](verification/data/reserve_checked.csv) isolate one independent critical MAC challenge per device on both meshes. The main panel uses 20 directly supported scenarios and 37 R6 predictions per mesh. [Additional active-scenario checks](verification/data/reserve_stress_outcomes.csv) update that split to 22 and 35. A separate [complex-cloak comparison](verification/data/reserve_duel.csv) with 24 supported scenarios and 33 predictions recovers a candidate excluded by the empirical allowance. See the [Pareto sets](verification/data/reserve_profiles.csv), [decisions](verification/data/reserve_outcomes.csv), and [research layouts](verification/data/reserve_accepted.npz). These are numerical screening results. The paper layouts and CAD are unchanged.

## Cross-scenario compensation and paired layout changes

The [six-device comparison](verification/BRIDGE_ZH.md) investigates the [nonconformal reversal](verification/BRIDGE_GAIN_ZH.md) and [paired changes in the circular cloak](verification/BRIDGE_LOCAL_ZH.md). The [derivation](verification/BRIDGE_METHOD_ZH.md) and [audit](verification/BRIDGE_AUDIT_ZH.md) describe the equal-budget R6 and MF-DCO runs. A [0.10 μm/s equivalent velocity allowance](verification/BRIDGE_TOL_ZH.md) is a design assumption. Per mesh, 8 MAC fields and 10 associated gap evaluations support 18 scenarios. The other 39 rely on calibrated R6 predictions. The [paired observations](verification/data/bridge_matched.csv), [finite Pareto sets](verification/data/bridge_profiles.csv) and [decisions](verification/data/bridge_outcomes.csv) distinguish the frozen choices from later screening. The [57-scenario](verification/data/bridge_accepted.npz), [zero-allowance](verification/data/bridge_strict.npz) and [18-scenario](verification/data/bridge_supported.npz) layouts are research outputs. The paper layouts and CAD are unchanged.

## Pointwise manufacturing constraints and local design

The [six-device study](verification/COOP_ZH.md) examines [gain recovery in the complex concentrator](verification/COOP_GAIN_ZH.md) and [local changes to the circular cloak](verification/COOP_CLOAK_ZH.md). The [derivation](verification/COOP_METHOD_ZH.md) and [independent audit](verification/COOP_AUDIT_ZH.md) cover device-specific R6 proposals, equal-budget MF-DCO ablations, paired comparisons and continuous lid-gap checks. On each mesh, 17 of 57 scenarios have direct in-plane field support, including 10 fixed-depth gap evaluations. The remaining 40 use calibrated R6 predictions. See the [paired observations](verification/data/coop_matched.csv), [Pareto sets](verification/data/coop_revised.csv) and [policy comparisons](verification/data/coop_adjudication.csv). The [loss-constrained](verification/data/coop_revised.npz), [dual-constrained](verification/data/coop_dual.npz) and [17-scenario](verification/data/coop_direct17.npz) layouts are research outputs. The paper designs and CAD remain unchanged.

## Short-pillar gain constraints and matched ablations

The [six-device study](verification/FLOOR_ZH.md) connects the [circular cloak’s nominal and combined-error trade-off](verification/FLOOR_CLOAK_ZH.md) with the [complex concentrator’s gain deficit](verification/FLOOR_GAIN_ZH.md). The [R6 and MF-DCO formulation](verification/FLOOR_METHOD_ZH.md) sets separate short-pillar limits on each grid. Three candidate generators use the same starts, 264 design R6 factorizations and 16 new MAC solves per device and arm. The [audit](verification/FLOOR_AUDIT_ZH.md), [direct candidate sets](verification/data/floor_front.csv), [research layouts](verification/data/floor_winners.npz) and [matched comparisons](verification/data/floor_summary.csv) distinguish candidate generation from final acceptance. Of the 57 scenarios per mesh, 14 use direct in-plane fields including fixed-lid gap calculations and 43 use calibrated R6 predictions. These research designs leave the paper and CAD releases unchanged.

## Competing tolerances and nominal performance

The [six-device study](verification/BALANCE_ZH.md) investigates [thicker walls and short pillars](verification/BALANCE_COMP_ZH.md) and [nominal losses in two devices](verification/BALANCE_NOM_ZH.md). Its [R6 and MF-DCO formulation](verification/BALANCE_METHOD_ZH.md) enforces functional and nominal requirements, then compares peak and relative losses across competing states. The [direct front](verification/data/balance_front.csv), [six research layouts](verification/data/balance_winners.npz), and [matched results](verification/data/balance_summary.csv) cover two meshes. The 57-state evaluation combines direct planar MAC solutions, fixed-cover gap elimination, and calibrated R6 predictions. The prior paper and CAD releases are unchanged.

## Functional constraints under manufacturing variation

The [functional Pareto study](verification/GUARD_ZH.md) traces the [circular rotator’s angle and distortion](verification/GUARD_ROTATION_ZH.md) and the [complex concentrator’s response to thicker pillars](verification/GUARD_GROWTH_ZH.md). It couples a [channel-calibrated R6 search](verification/GUARD_METHOD_ZH.md) with whole-array checks of the functional requirements on both grids. The [six research layouts](verification/data/guard_winners.npz), [direct Pareto comparisons](verification/data/guard_front.csv) and [53-scenario results](verification/data/guard_panel.csv) are archived separately from the paper designs and CAD. The 53-scenario protocol combines direct channels, gap elimination and reduced-order predictions.

## Joint shape, orientation and group optimization

The [two-grid Pareto study](verification/JOINT_ZH.md) examines why the circular rotator lost performance after geometric repair. It tests section changes, pillar rotations and grouped substitutions from three feasible starts per device. The [optimization derivation](verification/JOINT_METHOD_ZH.md) and [finite-front analysis](verification/JOINT_FRONT_ZH.md) distinguish R6 screening, whole-array decisions under a nominal loss limit and subsequent verification on 53 scenarios. Both the [primary](verification/data/joint_winners.npz) and [secondary layouts](verification/data/joint_secondary.npz) are archived research candidates. The original paper layouts and CAD are unchanged.

## Manufacturing-aware reoptimization

The [six-device comparison and reproduction guide](verification/FABRICATION_ZH.md) follows the [discrete robust optimization derivation](verification/FAB_MODEL_ZH.md) and [R6 adjoint verification](verification/FAB_ADJOINT_ZH.md). The [six new layouts](verification/data/fab_winners.npz) are separate research outputs. The original paper designs and partner CAD remain unchanged. Each new layout uses the same three-start budget, exact nominal whole-array calibration, and a two-grid evaluation across 53 scenarios.

## Manufacturing tolerance study

The [Chinese study and reproduction guide](verification/TOLERANCE_ZH.md) compares all 18 locked 40 mm layouts under wall shifts, rounding, local shrinkage, height changes and lid gaps. It separates feature and clearance limits from hydraulic ranking. See the [model derivation](verification/TOL_MODEL_ZH.md), [per-layout decisions](verification/data/tol_decision.csv) and [numerical evidence](verification/data/tol_study.json). The pressure estimates assume open affine loading. The stress scenarios carry no measured production probabilities.

## Quick Start

### Tier 1 — Zero-MKL Offline Verification & Layout Export (~15 s, no `pypardiso`, no `.git` required)

The core tests, offline benchmark summaries and SHA-256-verified $50\times 50$ layout exports run with `numpy`, `scipy` and `matplotlib`. [CI](.github/workflows/ci.yml) runs the CAD-dependent round trips separately.

```bash
pip install -r requirements.txt

# Run the unit tests. Optional CAD tests run when the CAD dependencies are installed.
python -B -m unittest discover -s verification -t . -p "test_*.py"

# Inspect the 12-arm paper-mainline vs. SI benchmark summary (zero PDE solves)
python -B -m verification.paper_design inspect

# Reconstruct, SHA-256 verify, and export any locked 50x50 metamaterial layout
python -B -m verification.paper_design inspect --arm circ_cloak_free --policy common --output circ_cloak_free.npz
```

### 40 mm CAD from locked designs

Use a source checkout for the archived layouts. The [CAD guide and six-device checks](verification/CAD_MFDCO_ZH.md) describe the design hashes, measured clearances, Gmsh round trips, and process limitations. See the [3D acceptance and traceability report](verification/CAD_PRISM_ZH.md) for the [STEP derivation](verification/CAD_STEP_ZH.md), [disk-probe study](verification/CAD_PROCESS_ZH.md) and [individual cells requiring review](verification/data/cad_manufacturing_cells.csv).

```bash
python -m pip install ".[cad]"
python -B scripts/export_partner_cad_package.py --device circ_cloak --layout-npz circ_cloak_free.npz

# Compare six devices under both boundary conditions, six V6 controls and the reference rotator
git fetch origin v6-tomas-supershapes
python -B scripts/export_partner_cad_package.py --all-devices --source both --boundary both --jobs 4 --output-dir output/cad_all

# Repeat the same ordered designs and dimensions in a fresh directory
python -B scripts/export_partner_cad_package.py --replay output/cad_all/replay.json
```

The default is the paper's plain/common free-boundary decision. Select `--source v6` to reproduce the original controls. All CAD formats must pass readback before the exporter writes distribution archives. Each Review ZIP is strictly below 20,000,000 bytes. The full CAD ZIP includes both STEP variants, STL, DXF, drawings, locked layouts and a file manifest. The [two-writer regression](verification/data/cad_delivery_regression.json) records the distribution checksums and the uniform-background hydraulic estimates.

### Tier 2 — Recommended Paper-Mainline Design Pipeline (`verification/paper_design.py`)

For live full-domain ($1000\times 1000$ to $2000\times 2000$, ~2M–8M DOFs) 2D Stokes MAC solves and R6 interface sweeps, install Intel MKL PARDISO (`pip install pypardiso`) and fetch the raw V6 microstructure catalog branch once (`git fetch origin v6-tomas-supershapes`):

```bash
# Default lightweight paper mainline: unified wall + 3-start plain MF-DCO + common R6 (12 R6, 2 M20 MAC)
python -B -m verification.paper_design run work_dir --device circ_cloak --policy common

# Adaptive interval-enclosure screening (~16 R6) + optional 6-step Sylvester residual certification
python -B -m verification.paper_design run work_dir --device circ_cloak --matched --policy screen --certify
```

### Tier 3 — Full Baseline Paper Reproduction (`reproduction/`)

```bash
python -m reproduction.run_all
```

Reproduces the 2,500-unit periodic Stokes homogenization database (**Fig. 3b**), unit matching & error analysis (**Figs. 1g, 3c–d**), functional unit validation (**Fig. 4**), continuum Darcy FEM (**Fig. 2**), and full-domain $1000\times 1000$ cut-cell Stokes EM simulations (**Figs. 5–7**). See [`reproduction/README.md`](reproduction/README.md).

---

## Research Map: Paper Mainline vs. Supplementary Information (SI)

To separate core methodological contributions from ablations and negative/falsification findings, the repository is organized into two tiers (all 39 technical reports in `verification/` are indexed below):

### Part I — Paper Mainline (Core Methodology)

| Track | Core Contribution & Verified Numbers | Documentation & Key Artifacts |
| :--- | :--- | :--- |
| **Foundation** (`reproduction/` + V1–V5) | Non-singular exponential radial map matching $\kappa_1,\kappa_2,\kappa_3 \le 7.4\times 10^{-5}$; Eq. (5) typo fix; 172× scale audit; periodic PARDISO `mtype=11` fix; extended rectangle DB (5.8× diagonal anisotropy jump); $h_{\min}\ge 8\,\mu\text{m}$; 4-param MF-DCO; $3\times 3$ non-periodic coupling | [`reproduction/README.md`](reproduction/README.md) · [`REPORT.md`](verification/REPORT.md) · [`summary_metrics.json`](reproduction/data/summary_metrics.json) · [`figV1`](verification/figures/figV1_theory_8_1_to_8_3.png)–[`figV18`](verification/figures/figV18_v5_3x3_nonperiodic.png) |
| **Pillar 1: Lattice Rotation** (`lattice`) | $D_4$ $O(s)$ vs. $D_6$ $O(s^2)$ rotational coupling scaling; exact circular-cell 1st/2nd shape derivatives $\beta_4, \beta_6$; 2/3/5-angle Chebyshev-SPD predictor (**-91.1%** error on 9,023 held-out angles; **-32.51%** folded angles on full V6 catalog) | [`LATTICE_COUPLING_ZH.md`](verification/LATTICE_COUPLING_ZH.md) · [`SHAPE_DERIVATIVE_ZH.md`](verification/SHAPE_DERIVATIVE_ZH.md) · [`LATTICE_WALL_SHEAR_ZH.md`](verification/LATTICE_WALL_SHEAR_ZH.md) · [`LATTICE_MFDCO_ZH.md`](verification/LATTICE_MFDCO_ZH.md) · [`lattice_mfdco_summary.csv`](verification/data/lattice_mfdco_summary.csv) |
| **Pillar 2: Neighbor Coupling** (`neighbor`) | **$\pm\pi/8$ checkerboard non-identifiability theorem** ($k_C=\Theta(\delta^2)$ vs. $k_U\ge k_*>0$; **37.79%** lower bound at $8.92\,\mu\text{m}$); complex rotator counterfactual (**95.07%** from map parameter $B$); exact MAC Schur identity ($\le 5.64\times 10^{-13}$) | [`ROTATOR_DIAGNOSIS_ZH.md`](verification/ROTATOR_DIAGNOSIS_ZH.md) · [`NEIGHBOR_SCHUR_ZH.md`](verification/NEIGHBOR_SCHUR_ZH.md) · [`NEIGHBOR_BUDGET_ZH.md`](verification/NEIGHBOR_BUDGET_ZH.md) · [`NEIGHBOR_MFDCO_ZH.md`](verification/NEIGHBOR_MFDCO_ZH.md) · [`neighbor_mfdco_summary.csv`](verification/data/neighbor_mfdco_summary.csv) |
| **Pillar 3: R6 Static Condensation** (`port`) | 6-mode interface Schur condensation (**~2.1M → 63,802 DOFs, -97%**); **8.54×** hot-cache speedup vs. M14; **-84.21%** $e_W$; 10/12 top-1 hit (regret $7.2\times 10^{-6}$); 8th-order radial mode $d$ + continuous $\det J$ certificate; matched boundary improves core CV on 6/6 devices | [`PORT_OPERATOR_ZH.md`](verification/PORT_OPERATOR_ZH.md) · [`PORT_BENCHMARK_ZH.md`](verification/PORT_BENCHMARK_ZH.md) · [`PORT_MAPS_ZH.md`](verification/PORT_MAPS_ZH.md) · [`PORT_INTERFACES_ZH.md`](verification/PORT_INTERFACES_ZH.md) · [`PORT_MFDCO_ZH.md`](verification/PORT_MFDCO_ZH.md) · [`port_mfdco_summary.csv`](verification/data/port_mfdco_summary.csv) |
| **Pillar 4: Cross-Grid Minimax** (`grid`) | Reversal decomposition (**86.4%** from signed core drift $t_*=-0.01064$); discovery of M25 `0.56` pillar tie bug (54,131 pressure points); cross-grid R6 transfer (**-78.3%** M30 MAE) + Minimax Regret (12/12 optimal vs. 5/12, **-58.02%** worst regret, independent M35 **7/7 wins**, **-5.99%** mean $L$) | [`GRID_THEORY_ZH.md`](verification/GRID_THEORY_ZH.md) · [`GRID_REVERSAL_ZH.md`](verification/GRID_REVERSAL_ZH.md) · [`GRID_GEOMETRY_ZH.md`](verification/GRID_GEOMETRY_ZH.md) · [`GRID_ALIGNMENT_ZH.md`](verification/GRID_ALIGNMENT_ZH.md) · [`GRID_RESIDUAL_ZH.md`](verification/GRID_RESIDUAL_ZH.md) · [`GRID_MFDCO_ZH.md`](verification/GRID_MFDCO_ZH.md) · [`grid_decisions.csv`](verification/data/grid_decisions.csv) |
| **Pillar 5: Unified Wall & Residual Bounds** (`limit` core) | Unified unit-pitch wall sampling ($|\phi|\le 10^{-12}\to 0$) cuts M25 background CV from `0.02188` to **`3.0e-6`** (correcting 75/252 M25 pair flips); 6-step local-relaxation CG + Sylvester residual-bound certificates (**72/72 = 100%** coverage, **23/24** pairs separated) | [`LIMIT_THEORY_ZH.md`](verification/LIMIT_THEORY_ZH.md) · [`LIMIT_STENCIL_ZH.md`](verification/LIMIT_STENCIL_ZH.md) · [`LIMIT_CELL_ZH.md`](verification/LIMIT_CELL_ZH.md) · [`LIMIT_RESIDUAL_ZH.md`](verification/LIMIT_RESIDUAL_ZH.md) · [`LIMIT_MFDCO_ZH.md`](verification/LIMIT_MFDCO_ZH.md) · [`limit_decisions.csv`](verification/data/limit_decisions.csv) |

### Part II — Supplementary Information (SI): Ablations, Negative Results & High-Budget Reference

| Track | Key Finding (Diagnostic / Ablation / Falsification) | Documentation & Data |
| :--- | :--- | :--- |
| **SI-A: Finite-Thickness Band Rules** (`band`) | Proves complex cloak is **99% catalog-limited** in the mid-shell via region swaps and 6-mode adjoints; finite-thickness Rule B worsens M30 (`+0.78%`), while conservative Rule C gives only marginal M30 gain (`-1.32%`, 5/12 arms better) | [`BAND_DIAGNOSIS_ZH.md`](verification/BAND_DIAGNOSIS_ZH.md) · [`BAND_SWAP_ZH.md`](verification/BAND_SWAP_ZH.md) · [`BAND_ADJOINT_ZH.md`](verification/BAND_ADJOINT_ZH.md) · [`BAND_RULE_ZH.md`](verification/BAND_RULE_ZH.md) · [`BAND_LAMINATE_ZH.md`](verification/BAND_LAMINATE_ZH.md) · [`BAND_CONSERVATION_ZH.md`](verification/BAND_CONSERVATION_ZH.md) · [`BAND_MFDCO_ZH.md`](verification/BAND_MFDCO_ZH.md) · [`band_all_grids.csv`](verification/data/band_all_grids.csv) |
| **SI-B: Leave-One-Out Bounds & Generation Ablations** (`limit` SI) | Shows 6 devices are insufficient for distribution-free 90% finite-sample ordering bounds (307/756 resolved, 1 error), motivating deterministic residual bounds; documents negative results for continuum proxy `phase` (0/24 changes) and `early` generation (+72.4% mean $R$, round rotator F regression) | [`LIMIT_HISTORY_ZH.md`](verification/LIMIT_HISTORY_ZH.md) · [`LIMIT_MFDCO_ZH.md`](verification/LIMIT_MFDCO_ZH.md) · [`limit_guard_decisions.csv`](verification/data/limit_guard_decisions.csv) |
| **SI-C: Layout-Dependent Tangent & Path-Integral Sampling** (`tangent`) | Falsifies 1st-order JVP linearization on full discrete swaps (median rel. err `1.08–1.22`); path-integrated projection + active variance sampling achieves best 3-grid $R$ (`mixed/active`: `0.00157`) and best held-out M35/M40 (`integral/active`: `0.03561 / 0.03439`) at ~2.4× the cost of lightweight `plain/common` | [`TANGENT_THEORY_ZH.md`](verification/TANGENT_THEORY_ZH.md) · [`TANGENT_DIAGNOSIS_ZH.md`](verification/TANGENT_DIAGNOSIS_ZH.md) · [`TANGENT_SCHUR_ZH.md`](verification/TANGENT_SCHUR_ZH.md) · [`TANGENT_GLOBAL_ZH.md`](verification/TANGENT_GLOBAL_ZH.md) · [`TANGENT_TRANSFER_ZH.md`](verification/TANGENT_TRANSFER_ZH.md) · [`TANGENT_MFDCO_ZH.md`](verification/TANGENT_MFDCO_ZH.md) · [`tangent_decisions.csv`](verification/data/tangent_decisions.csv) |

---

## 12-Arm Paper-Mainline Benchmark Summary (Unified Wall)

Reproduced offline by `python -B -m verification.paper_design inspect` across all 6 devices × 2 boundary conditions (free & matched):

| Tier | Policy | Mean 3-Grid $R$ | Max $R$ | M30 $L$ | Held-out M35 $L$ | Held-out M40 $L$ | R6 Solves | Lift Solves | Proxy Time (s/arm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mainline Baseline | `plain / legacy` (M20 only) | `0.00304` | `0.00970` | `0.03848` | `0.03847` | — | `8.0` | `0.0` | `379.3` |
| **Mainline Default** | **`plain / common` (12 R6)** | **`0.00192`** | **`0.00440`** | **`0.03646`** | **`0.03619`** | — | **`12.0`** | **`0.0`** | **`418.1`** |
| **Mainline Enhanced** | **`plain / screen` (~16 R6)** | **`0.00160`** | **`0.00379`** | **`0.03657`** | **`0.03620`** | — | **`15.8`** | **`0.0`** | **`505.1`** |
| Mainline Certified | `plain / certified` (`screen` + 6-step) | `0.00160` | `0.00379` | `0.03657` | `0.03620` | — | `15.8` | `4.2` | `842.7` |
| SI Reference | `SI: plain / flat` (22 R6 + lift) | `0.00177` | `0.00334` | `0.03652` | `0.03612` | `0.03497` | `22.0` | `6.0` | `1027.1` |
| SI Reference | `SI: mixed / active` | `0.00157` | `0.00311` | `0.03636` | `0.03612` | `0.03484` | `22.0` | `6.0` | `1041.0` |
| SI Reference | `SI: integral / active` | `0.00165` | `0.00402` | `0.03575` | `0.03561` | `0.03439` | `22.0` | `6.0` | `989.7` |

---

## Baseline Reproduction Benchmarks (Zhu et al., IJHMT 2026)

| Device | Avg Unit Error $\sigma$ (Euclid / Rel-Opt / Paper) | Continuum Core Ratio / Rot (Paper) | EM Core Grad Ratio / Rot | Paper Perf Err (Paper) |
| :--- | :---: | :---: | :---: | :---: |
| Circular Cloak (L→R) | 3.49% / 3.34% / 3.56% | `0.371` (`0.368`) | `0.594` (paper `0.578`) | `22.3%` (`20.98%`) |
| Circular Concentrator (L→R) | 3.62% / 3.25% / 3.71% | `1.497` (`1.498`) | `1.305` (paper `1.373`) | `19.3%` (`12.43%`) |
| Circular Rotator (L→R) | 7.37% / 3.61% / 6.43% | `+59.8°` (`60°`) | `+33.8°` (`+34.4°` at $M_{\text{cell}}=30$) | — |
| Complex Cloak (L→R / T→B) | 3.56% / 3.30% / 3.63% | `0.372` / `0.371` | `0.622` / `0.619` | `25.0%` / `24.7%` |
| Complex Concentrator (L→R / T→B) | 3.41% / 3.24% / 3.50% | `1.642` / `1.642` | `1.392` / `1.394` | `25.0%` / `24.9%` |
| Complex Rotator (L→R / T→B) | 3.42% / 3.27% / 3.35% | `+23.4°` / `+23.4°` | `+14.9°` / `+14.2°` | — |

---

## Repository Structure

```text
.
├── README.md                      # Top-level overview & Paper Mainline / SI research map
├── PAPER_GUIDE_ZH.md              # Publication-oriented guide & reviewer reproducibility protocol (ZH)
├── pyproject.toml                 # Package metadata, core & optional [mkl] dependencies, CLI entry point
├── requirements.txt               # Core zero-MKL dependencies (numpy, scipy, matplotlib)
├── LICENSE                        # MIT License
├── .github/workflows/ci.yml       # Automated GitHub Actions CI (Python 3.11 & 3.13, zero-MKL)
├── reproduction/                  # Complete reproduction of Zhu et al. (IJHMT 2026)
│   ├── geometry.py                # Polar curves R1(θ), R2(θ), R3(θ) (Eqs. 11–12) & region masks
│   ├── transforms.py              # Unimodular permeability tensor fields (exponential & linear modes)
│   ├── homogenization.py          # 50×50 periodic 2D Stokes DB (2,500 units) & unit matching
│   ├── continuum_solver.py        # 2D anisotropic Darcy Q1 FEM solver
│   ├── em_solver.py               # Full-domain 2D Stokes MAC cut-cell solver (lazy pypardiso + SciPy fallback)
│   ├── plotting.py / run_all.py   # Figure generation (Figs. 1g, 2–7) & end-to-end driver
│   ├── README.md                  # Technical reproduction notes
│   ├── data/                      # Cached 50×50 Stokes DB & summary_metrics.json
│   └── figures/                   # Reproduced publication figures (fig1g, fig2–fig7)
└── verification/                  # Systematic audit, reduced-order methods, robust design & certification
    ├── paper_design.py            # Recommended Paper-Mainline CLI (`inspect` offline / `run` live)
    ├── REPORT.md                  # Detailed quantitative audit report (V1–V5)
    ├── study_*.py / run_*.py      # V1–V5 verification studies, plots (figV1–figV18), and drivers
    ├── lattice_*.py               # Pillar 1: D4/D6 rotational coupling, shape derivatives & MF-DCO
    ├── neighbor_*.py              # Pillar 2: checkerboard non-identifiability & exact MAC Schur operators
    ├── port_*.py / deploy_port.py # Pillar 3: 6-mode interface static condensation (R6) & matched maps
    ├── grid_*.py                  # Pillar 4: cross-grid drift decomposition, transfer & minimax selection
    ├── limit_*.py                 # Pillar 5 (+ SI-B): unified wall sampling, residual bounds & guard rules
    ├── band_*.py / replay_band.py # SI-A: mid-shell catalog diagnosis, adjoints & finite-thickness ablations
    ├── tangent_*.py               # SI-C: JVP falsification, path-integral projection & active sampling
    ├── _v6_frozen/                # 4 SHA-256-verified frozen V6 geometry/macro modules (zero-.git portability)
    ├── test_*.py                  # 39 unittest suites (213 tests, zero-MKL & zero-.git verified)
    ├── *_ZH.md                    # 38 Chinese technical derivations & study reports (all indexed above)
    ├── data/                      # Frozen JSON/CSV/NPZ verification tables & locked layouts
    └── figures/                   # 47 publication figures across V1–V5 and all 7 research tracks
```

## License

Released under the [MIT License](LICENSE).
