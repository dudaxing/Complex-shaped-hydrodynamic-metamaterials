# Complex-Shaped Hydrodynamic Metamaterials (`v6-tomas-supershapes`)

[![Branch](https://img.shields.io/badge/branch-v6--tomas--supershapes-0072B2.svg)](#)
[![All-6 Loss Reduction](https://img.shields.io/badge/All--6%20Omnidirectional%20Loss--84.4%25-009E73.svg)](#headline-benchmark-original-paper-vs-current-final-all-6-devices)
[![9-Case Paper Error](https://img.shields.io/badge/9--Case%20Paper%20Perf%20Error--91.0%25-009E73.svg)](#1-to-1-reproduction--upgrade-across-all-9-paper-flow-cases)
[![Manufacturability](https://img.shields.io/badge/Strict%20Dual%20%E2%89%A58.0%20%CE%BCm-6%2F6%20Pass%20(0%20Overlaps)-E69F00.svg)](#complete-lithography-ready-device-blueprints-all-6-devices)
[![Stokes EM](https://img.shields.io/badge/Pore--Scale%20Stokes%20EM-1250%C3%971250%20M25%20(3.4M%20DOFs)-5D6D7E.svg)](#reviewer-defense-validation-m25-grid-convergence--wafer-etch-tolerance)

Complete Python numerical reproduction, physics audit, multi-family microscale super-shape discovery, differentiable continuum–pore co-design, 3D Hele-Shaw Brinkman & finite-$Re$ Navier–Stokes verification, crystallographic lattice-symmetry exploration ($D_4$ 2-Louver vs. equal-area hexagonal $D_6$), and submission-ready *Nature Communications* manuscript pipeline built upon:

> X. Zhu, W. Sha, X. Huang, Z. Zhou, W. Ma, H. Zhang, *"Design of complex-shaped hydrodynamic metamaterials based on functional unit assembly"*, **International Journal of Heat and Mass Transfer** 269 (2026) 129131.

<p align="center">
  <img src="paper/figures/Fig1.png" width="96%" alt="Fixed-Lattice Permeability Tensor Coupling Law and End-to-End Framework">
  <br>
  <em><b>Figure 1 | Fixed-lattice permeability coupling breakdown and end-to-end co-design framework.</b> Rotating an anisotropic micropillar in place inside a fixed periodic lattice invalidates analytical rotation R K(0) Rᵀ (up to 93% anisotropy collapse at 45°). Replacing it with fixed-lattice full-tensor Stokes homogenization, 5-member super-shape + Active-Gielis-9D libraries, exact globally invertible coordinate maps, and 2-pass multi-fidelity co-design slashes omnidirectional device error by 74%–91% under strict ≥8.0 μm dual manufacturability.</em>
</p>

---

## Headline Benchmark: Original Paper vs. Current Final (All 6 Devices)

Evaluated head-to-head via `python -m verification.run_capstone_paper_vs_current` on the identical `1000×1000` ($M_{20}$, ~2M DOFs) 2-basis continuous omnidirectional cut-cell Stokes EM solver (`rel_res ≤ 1.8e-10`, `n_overlaps = 0`), combining fixed-lattice full-tensor homogenization, exact globally invertible coordinate maps, our unified `100,741`-entry strict `≥8.0 μm` multi-family super-shape + Active-Gielis-9D library, and 2-pass full-matrix MF-DCO:

| Device (Target) | Paper Gen 0 $L$ (`E / J`) | **Current Final $L$ (`E / J`)** | **Combined $L$ Δ** | Paper Core → **Current Core** | `M25` (`1250²`) $L$ | Strict Dual `≥8.0 μm` (`h / g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Circular Cloak (`g=0.368`) | `0.2772` (`0.141 / 0.239`) | **`0.0388`** (`0.039 / 0.004`) | **`-86.0%`** | `0.607` → **`0.372`** (`1.1%` err) | **`0.0263`** | `8.0 / 10.0 μm ✓` |
| Circular Conc. (`g=1.500`) | `0.2595` (`0.124 / 0.228`) | **`0.0332`** (`0.033 / 0.004`) | **`-87.2%`** | `1.272` → **`1.496`** (`0.3%` err) | **`0.0321`** | `8.0 / 16.3 μm ✓` |
| Circular 60° Rot (`+60°`) | `0.5175` (`0.207 / 0.474`) | **`0.1329`** (`0.108 / 0.078`) | **`-74.3%`** | `+31.7° / 0.87` → **`+55.6° / 0.98`** | **`0.1235`** | `8.0 / 8.1 μm ✓` |
| Complex Cloak (`g=0.368`) | `0.2936` (`0.095 / 0.278`) | **`0.0360`** (`0.035 / 0.007`) | **`-87.7%`** | `0.628` → **`0.369`** (`0.2%` err) | **`0.0288`** | `8.0 / 8.3 μm ✓` |
| Complex Conc. (`g=1.649`) | `0.3371` (`0.085 / 0.326`) | **`0.0294`** (`0.028 / 0.009`) | **`-91.3%`** | `1.341` → **`1.645`** (`0.2%` err) | **`0.0267`** | `8.0 / 15.2 μm ✓` |
| Complex 22.5° Rot (`+22.5°`) | `0.1869` (`0.095 / 0.161`) | **`0.0215`** (`0.022 / 0.001`) | **`-88.5%`** | `+13.7° / 0.96` → **`+22.51° / 1.00`** | **`0.0159`** | `8.0 / 10.3 μm ✓` |
| **6-Device Mean** | `0.3120` (`0.124 / 0.284`) | **`0.0486`** (`0.044 / 0.017`) | **`-84.4%`** | **Gain Err `31.2% → 0.57%`** | **`0.0422`** | **`6/6` Pass, `0` ovlp** |

> **Layer-3 Differentiable Continuous Field Optimization Breakthrough (Track B1)**: Removing discrete lookup quantization via exact discrete-adjoint Q1-FEM Darcy optimization (`4,326–6,076` continuous geometric DOFs, FD gradient check `3.15e-8`, strict `h ≥ 8.1 μm, g ≥ 8.5 μm, 0 overlaps`) further slashes Circular Cloak $M_{20}$ loss by **`-44.6%`** to **`L = 0.0215` (`-92.2%` vs. Paper, `E_worst = 0.0191`)**.

<p align="center">
  <img src="paper/figures/Fig4.png" width="96%" alt="Circular Metadevices 1-to-1 Pore-Scale Stokes EM Comparison">
  <br>
  <em><b>Figure 4 | Circular metadevices (Cloak, Concentrator, 60° Rotator):</b> Full 1000×1000 pore-resolved Stokes pressure fields, isobars, and exact observation-line profiles comparing Continuum ideal, Original Paper EM, and our strict ≥8.0 μm final designs (performance error cut by 86%–98%).</em>
</p>

<p align="center">
  <img src="paper/figures/Fig5.png" width="96%" alt="Complex-Shaped Omnidirectional Metadevices L-to-R and T-to-B Comparison">
  <br>
  <em><b>Figure 5 | Non-axisymmetric 3-lobe complex metadevices under orthogonal L→R and T→B inflows:</b> Full pore-scale validation across all 6 complex flow cases (Paper Fig. 7), reducing 9-case global performance error from 28.87% to 2.61% (-91.0%) and external pressure RMS by 62.8%.</em>
</p>

---

## 5-Member Independent Microscale Exploration → Simultaneous Integration (`0% Rect`)

Each non-rectangular microscale family (`S1` Ellipse, `S2` Capsule, `S3` Superellipse $n\neq 2$, `S4` Fish, `S5` Active-Gielis-9D) was first densely explored independently (`230,591` total fixed-lattice full-tensor `N=40` Stokes entries) against `S0` Rectangle, and then integrated simultaneously (`Int_5Member`, `0%` rectangles):

- **Strict `≥8.0 μm` Manufacturing Re-Ranking**: `S2` Capsule suffers **0% tip-pinching loss** (`#1` single-member 3D voxel coverage `28.2%`, `#1` `m=0` territory `33.5%`), `S3` Superellipse leads single-member 3D Riemannian volume (`V = 52.9`), and `S5` Active-Gielis-9D holds the `N=150`-confirmed `22.5°` rotator record (`d_SPD = 0.6979` vs. `S0 Rect 0.7526`).
- **Super-Additive 5-Member Synergy**: Simultaneous 5-member integration expands strict `≥8.0 μm` 3D Riemannian volume by **`+24.2%`** over the single best member (`52.9 → 65.7`, **`+69.8%`** over `S0 Rect` `38.7`, **`+194%`** geometric `V = 117.8` vs. Paper `V2`), achieves lower unit-matching error than every single member on `6/6` devices, and achieves **`L = 0.0483 (-84.5% vs. Paper)`** with **0% rectangles**!

<p align="center">
  <img src="paper/figures/Fig2.png" width="96%" alt="5-Member Independent vs Simultaneous Integration in 3D SPD(2) Manifold">
  <br>
  <em><b>Figure 2 | 5-Member microscale exploration vs. simultaneous integration in true 3D SPD(2) reachable space:</b> Independent family envelopes, strict ≥8.0 μm manufacturing re-ranking, super-additive 3D Riemannian volume synergy (+69.8% vs. S0 Rect), and controlled all-6 M20 EM benchmark.</em>
</p>

<p align="center">
  <img src="paper/figures/Fig3.png" width="96%" alt="Active-Gielis-9D Matrix-Log SPD Ensemble and N=150 Frontier Confirmation">
  <br>
  <em><b>Figure 3 | Active-Gielis-9D closed-loop discovery:</b> CUDA 5-member Matrix-Log SPD deep ensemble (val d_SPD = 0.040, 100% SPD) + parallel CMA-ES frontier expansion confirmed at N=150 PARDISO (rel_res ≤ 2.0×10⁻¹³).</em>
</p>

<details>
<summary><b>Click to expand additional 5-Member All-6 EM &amp; Microstructure CAD Figures (<code>figV40</code>, <code>figV41</code>)</b></summary>
<p align="center">
  <img src="verification/figures/figV40_five_member_all6_devices_em.png" width="94%" alt="5-Member All-6 M20 EM Controlled Comparison">
  <br><br>
  <img src="verification/figures/figV41_five_member_microstructure_showcase.png" width="94%" alt="Pure 5-Member 0% Rect Microstructure CAD Showcase">
</p>
</details>

---

## Complete Lithography-Ready Device Blueprints (All 6 Devices)

Every final device is strictly verified with conservative solid feature width $h_{\text{eff}} \ge 8.0\,\mu\text{m}$, inter-pillar fluid clearance $g_{\min} \ge 8.0\,\mu\text{m}$, and `0` overlaps across the entire `50×50` (`4×4 mm`) chip:

<p align="center">
  <img src="paper/figures/all6_devices_microstructure_schematic.png" width="98%" alt="Single-Sheet Microstructure Schematic of All 6 Hydrodynamic Metamaterial Devices with 6x Zooms">
  <br>
  <em><b>All-in-One 6-Device Microstructure Schematic:</b> Complete 50×50 (4×4 mm) multi-family super-shape blueprints paired with connected 6× magnified shell details (8×8 unit cells, a = 80 μm), actual micro-pillar silhouette legend (BG + S0–S5), family composition bars, and M25 performance metrics (85%–93% non-rectangular adoption, 0 overlaps).</em>
</p>

<details>
<summary><b>Click to view Fig. S1 &amp; individual standalone high-resolution CAD blueprints for all 6 devices</b></summary>

<p align="center">
  <img src="paper/figures/FigS1_all6_device_blueprints.png" width="92%" alt="Supplementary Figure S1: Full 50x50 CAD Blueprints">
</p>

<table>
  <tr>
    <td align="center" width="33%"><img src="paper/figures/devices/device_01_circ_cloak.png" width="100%" alt="Circular Cloak"><br><b>01. Circular Cloak</b> (<code>L=0.0388</code>)</td>
    <td align="center" width="33%"><img src="paper/figures/devices/device_02_circ_conc.png" width="100%" alt="Circular Concentrator"><br><b>02. Circular Concentrator</b> (<code>L=0.0332</code>)</td>
    <td align="center" width="33%"><img src="paper/figures/devices/device_03_circ_rot.png" width="100%" alt="Circular 60° Rotator"><br><b>03. Circular 60° Rotator</b> (<code>+55.6°</code>)</td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="paper/figures/devices/device_04_comp_cloak.png" width="100%" alt="Complex Cloak"><br><b>04. Complex Cloak</b> (<code>L=0.0360</code>)</td>
    <td align="center" width="33%"><img src="paper/figures/devices/device_05_comp_conc.png" width="100%" alt="Complex Concentrator"><br><b>05. Complex Concentrator</b> (<code>L=0.0294</code>)</td>
    <td align="center" width="33%"><img src="paper/figures/devices/device_06_comp_rot.png" width="100%" alt="Complex 22.5° Rotator"><br><b>06. Complex 22.5° Rotator</b> (<code>+22.51°</code>)</td>
  </tr>
</table>

</details>

---

## Reviewer-Defense Validation: `M25` Grid Convergence & Wafer Etch Tolerance

<p align="center">
  <img src="paper/figures/Fig6.png" width="96%" alt="M25 1250x1250 Grid Convergence and Isotropic SDF Etch Tolerance">
  <br>
  <em><b>Figure 6 | Reviewer-defense verification:</b> (a–b) All 6 devices improve monotonically upon grid refinement from M20 (1000×1000) to M25 (1250×1250, 3.18–3.42M DOFs, mean L: 0.0486 → 0.0422); (c–d) Under realistic wafer-level ±0.5 μm (and extreme ±1.0 μm) isotropic DRIE over-etching/deposition, all 6 devices retain 72.2%–90.8% loss reduction with zero channel clogging.</em>
</p>

---

## Next-Stage Physics, Lattice Symmetry Laws & Surrogates (Tracks A, B & C)

### Track A — Real 3D Microfluidic Physics: 2.5D Hele-Shaw Brinkman & Finite-$Re$ Navier–Stokes
- **Zero-Retuning 3D Chip Transfer ($H = 50\,\mu\text{m}, 80\,\mu\text{m}$)**: Dropping our 2D strict `≥8.0 μm` designs directly into shallow finite-depth $H=50\,\mu\text{m}$ ($\text{AR}=6.25$) microfluidic chips retains **`53.4%–70.8%`** loss reduction over Original Paper across all 6 devices (`circ_cloak: 0.3400→0.1241`, `circ_conc: 0.2929→0.0856`, `comp_rot: 0.2173→0.0728`).
- **Finite-$Re$ Nonlinear Navier–Stokes ($Re_p \le 10$ unit cells, $Re_p \le 2.0$ full devices)**: Centrosymmetric `S0/S2` verify exact `0.0000%` diode symmetry while asymmetric `S4 Fish` and polar `S5 Gielis(m=3)` break Purcell time-reversibility (`+2.56% / +3.69%` inertial drag, `+0.028% / +0.017%` non-reciprocal asymmetry at $Re_p=10$); full devices remain robust up to $Re_p=2.0$ (`circ_conc` gain drift only `0.7%`, `circ_rot` boosted `+54.44° → +54.98°`).

<p align="center">
  <img src="verification/figures/figV42_hele_shaw_brinkman_and_reynolds.png" width="95%" alt="Track A: 2.5D Hele-Shaw Brinkman and Finite-Re Navier-Stokes">
</p>

### Track B — TOMAS Layer-3 Differentiable Adjoint Opt (B1) & Square $D_4$ 2-Louver vs. Hexagonal $D_6$ Lattice (B2)
- **B1 (Exact Adjoint Q1-FEM Darcy + Continuous 9D Field Opt, `FD err = 3.15e-8`)**: Optimizes `4,326–6,076` continuous shell DOFs with strict `h ≥ 8.1 μm, g ≥ 8.5 μm, 0 overlaps` on 3/3 devices, slashing `circ_cloak` $M_{20}$ loss to **`L = 0.0215` (`-44.6%` beyond discrete co-design, `-92.2%` vs. Paper, `E = 0.0191`)**.
- **B2-i vs. B2-ii (Crystallographic Symmetry Law)**: At $80\,\mu\text{m}$ pitch under $\ge 8.0\,\mu\text{m}$ constraints, splitting a square-cell pillar into **staggered 2-louver split-vanes** (`22,224` entries) amplifies wall drag (`22.5°` $d_{N150}=0.8352$ vs. single Gielis `0.6979`, `<1%` organic adoption). Switching to an **equal-area hexagonal $D_6$ fixed lattice** ($a_{\text{hex}}=85.97\,\mu\text{m}$, $d_{\text{bg}}=50.86\,\mu\text{m}$, `15,573` entries) shifts high-anisotropy peaks to exact **$60^\circ$ periodicity** (`0°, 60°`), lowers the `15°` barrier to $d_{N80}=0.5175$, and boosts pure uncompensated Log $60^\circ$ $M_{20}$ rotation to **`+47.48°`** (`g=12.6 μm, 0 overlaps`).

<p align="center">
  <img src="verification/figures/figV43_layer3_and_lattice_breakthrough.png" width="95%" alt="Track B: Layer-3 Adjoint Opt and Unfolded D4 vs D6 Symmetry Law">
</p>

#### Detailed Geometry & Periodic Cut-Cell Stokes Flow Showcases: Square $D_4$ 2-Louver vs. Equal-Area Hexagonal $D_6$

<p align="center">
  <img src="verification/figures/figV45a_square_d4_2louver_showcase.png" width="95%" alt="Square D4 Staggered 2-Louver Unit-Cell Anatomy, N=60 Flow Comparison, Gallery and 5x Zoom">
  <br>
  <em><b>Square D₄ Staggered 2-Louver Showcase (<code>figV45a</code>):</b> (a) 80×80 μm unit-cell anatomy &amp; 40% transverse wall budget; (b) exact N=60 Stokes velocity under identical 22.5° forcing proving inter-vane viscous drag vs. Single Gielis-9D; (c) 4-mode DB gallery; (d) full-shell pure 2-louver rotator quadrant + 5× zoom.</em>
</p>

<p align="center">
  <img src="verification/figures/figV45b_hexagonal_d6_lattice_showcase.png" width="95%" alt="Equal-Area Hexagonal D6 Bravais Geometry, 60-deg vs 30-deg Stokes Flow, Gallery and Full Blueprint">
  <br>
  <em><b>Equal-Area Hexagonal D₆ Lattice Showcase (<code>figV45b</code>):</b> (a) Equal-area Wigner–Seitz parity (a_hex = 85.97 μm vs. a_sq = 80.0 μm) &amp; exact 1:√3 supercell; (b) exact N_x=52 Stokes flow contrasting the 60° unobstructed superhighway (R = 44.8×) vs. 30° baffled trough (R = 5.2×); (c) 0°–60° periodic gallery; (d) complete 4×4 mm Hex-D₆ 60° rotator (2,613 sites, 0 overlaps) + 5× zoom.</em>
</p>

### Track C — Exact $D_4$-Equivariant $3\times 3$ Non-Periodic Coupling Surrogate & Interface Post-Tuning
- Trained on `1,380` exact `90×90` $3\times 3$ supercell Stokes solves (uniform control `d_SPD = 8.01e-16`), our zero-centered $D_4$-equivariant residual surrogate (`uni_res = 0.0`, `D4 eq_err = 2.3e-10`) cuts held-out non-periodic prediction error by **`-74.8%`** overall (`0.1943 → 0.0489`) and **`-76.8%`** on sharp $R_1/R_2$ interfaces (`0.2304 → 0.0535`), reducing `Core CV` on 4/5 devices in full `M20` Stokes EM (`-9.1%` on `circ_conc`).

<p align="center">
  <img src="verification/figures/figV44_nonperiodic_3x3_surrogate.png" width="95%" alt="Track C: Exact D4-Equivariant 3x3 Non-Periodic Coupling Surrogate and Interface Tuning">
</p>

---

## 1-to-1 Reproduction & Upgrade Across All 9 Paper Flow Cases

<details>
<summary><b>Click to expand 1-to-1 Paper Cases Comparison Figures (<code>figV34</code>–<code>figV37</code>) &amp; Baseline Reproduction Benchmarks</b></summary>

<table>
  <tr>
    <td align="center" width="50%"><img src="verification/figures/figV34_paper_fig3_db_and_errors_cmp.png" width="100%" alt="Paper Fig 3 True Fixed-Lattice Error Audit"><br><b>Paper Fig. 3 Audit</b>: True fixed-lattice d_SPD cut <code>-81.2%</code></td>
    <td align="center" width="50%"><img src="verification/figures/figV35_paper_fig4_unit_validation_cmp.png" width="100%" alt="Paper Fig 4 Functional Units Validation"><br><b>Paper Fig. 4 Units (κ₁–κ₃)</b>: Fixed-lattice RMS cut <code>-80% to -92%</code></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="verification/figures/figV36_paper_fig5_circular_all3_cmp.png" width="100%" alt="Paper Fig 5 Circular Devices"><br><b>Paper Fig. 5 (Circular ×3)</b>: Perf Err cut <code>-86% to -98%</code></td>
    <td align="center" width="50%"><img src="verification/figures/figV37_paper_fig7_complex_all6_cmp.png" width="100%" alt="Paper Fig 7 Complex Omnidirectional"><br><b>Paper Fig. 7 (Complex ×6 L→R &amp; T→B)</b>: Mean Perf Err <code>2.61%</code></td>
  </tr>
</table>

### Original Paper Baseline Reproduction Benchmarks (`python -m reproduction.run_all`)

| Device | Avg Unit Error $\sigma$ (Euclid / Rel-Opt / Paper) | Continuum Core Ratio / Rot (Paper) | EM Core Grad Ratio / Rot | Paper Perf Err (Paper) |
| :--- | :---: | :---: | :---: | :---: |
| Circular Cloak (L→R) | 3.49% / 3.34% / 3.56% | `0.371` (`0.368`) | `0.594` (paper `0.578`) | `22.3%` (`20.98%`) |
| Circular Concentrator (L→R) | 3.62% / 3.25% / 3.71% | `1.497` (`1.498`) | `1.305` (paper `1.373`) | `19.3%` (`12.43%`) |
| Circular Rotator (L→R) | 7.37% / 3.61% / 6.43% | `+59.8°` (`60°`) | `+33.8°` (`+34.4°` at $M_{\text{cell}}=30$) | — |
| Complex Cloak (L→R / T→B) | 3.56% / 3.30% / 3.63% | `0.372` / `0.371` | `0.622` / `0.619` | `25.0%` / `24.7%` |
| Complex Concentrator (L→R / T→B) | 3.41% / 3.24% / 3.50% | `1.642` / `1.642` | `1.392` / `1.394` | `25.0%` / `24.9%` |
| Complex Rotator (L→R / T→B) | 3.42% / 3.27% / 3.35% | `+23.4°` / `+23.4°` | `+14.9°` / `+14.2°` | — |

</details>

---

## Quick Start & Key Entry Points

Install dependencies (`numpy`, `scipy`, `matplotlib`, `pypardiso`, `torch` for CUDA surrogates/adjoint opt) and run from the repository root:

```bash
# 1. Exact reproduction of Zhu et al. (IJHMT 2026) Figs. 1g–7
python -m reproduction.run_all

# 2. Capstone All-6-Devices benchmark & 1-to-1 All-9 Paper Flow Cases comparison
python -m verification.run_capstone_paper_vs_current
python -m verification.run_paper_cases_comparison

# 3. 5-Member Independent Exploration -> Simultaneous Integration (0% Rect)
python -m verification.run_five_member_integration

# 4. Reviewer-Defense R1 (all-6 M25 1250x1250) & R2 (±0.5/±1.0 um SDF tolerance)
python -m verification.run_reviewer_defense

# 5. Tracks A, B & C: 3D Brinkman/Re-NS, Layer-3 Adjoint & 2-Louver vs Hex D6, 3x3 D4 Surrogate
python -m verification.run_3d_brinkman_and_inertia
python -m verification.run_layer3_and_lattice
python -m verification.plot_lattice_geometry_showcase
python -m verification.run_nonperiodic_gnn_surrogate

# 6. Rebuild Nature Communications Main Figures (Fig1–Fig6), Device Gallery (FigS1–S3) & LaTeX Tables
python -m paper.build_nature_figures
python -m paper.build_device_gallery
python -m paper.generate_latex_tables
```

For full technical documentation, quantitative tables across all studies (V1–V6, 5-Member Integration, Reviewer Defense, Tracks A/B/C/E), and the submission-ready English LaTeX bundle, see:
- Quantitative Master Report: [`verification/REPORT.md`](verification/REPORT.md)
- *Nature Communications* Manuscript & SI: [`paper/manuscript.tex`](paper/manuscript.tex), [`paper/supplementary.tex`](paper/supplementary.tex), [`paper/references.bib`](paper/references.bib)
- Baseline Reproduction Notes: [`reproduction/README.md`](reproduction/README.md)

---

<details>
<summary><b>Click to expand Full Repository Structure</b></summary>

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
│   └── figures/             # fig1g, fig2–fig7 PNGs
├── verification/
│   ├── __init__.py
│   ├── study_theory.py / study_microscale.py / study_macro.py          # V1 audit & baseline fixes
│   ├── study_v2.py / study_v3.py / study_v4.py / study_v5.py           # V2–V5 co-design & MF-DCO
│   ├── study_v6_tomas_micro.py / study_v6_tomas_macro.py               # V6-A vs V6-B TOMAS Layer-1
│   ├── study_ellipse_reachability.py / study_four_family_reachability.py # S1/S4/S5 3D reachability
│   ├── study_gielis_active_explorer.py                                 # Active-Gielis-9D CUDA ensemble + CMA-ES
│   ├── study_five_member_integration.py                                # 5-Member independent -> simultaneous integration
│   ├── study_capstone_paper_vs_current.py / study_paper_cases_comparison.py # All-6 & 1-to-1 All-9 benchmarks
│   ├── study_reviewer_defense.py                                       # R1 (all-6 M25) & R2 (±0.5/±1.0 μm tolerance)
│   ├── study_3d_brinkman_and_inertia.py                                # Track A: 2.5D Brinkman & finite-Re NS
│   ├── study_layer3_and_lattice_breakthrough.py                        # Track B: Layer-3 adjoint + 2-Louver vs Hex D6
│   ├── study_nonperiodic_gnn_surrogate.py                              # Track C: 1,380 3x3 supercells + D4 surrogate
│   ├── plot_*.py / run_*.py                                            # Modular plotting & cached runner drivers
│   ├── REPORT.md            # Complete quantitative report (V1–V6, 5-Member, Reviewer Defense & Tracks A/B/C/E)
│   ├── data/                # Periodic Stokes DBs (S0–S5, 2-Louver, Hex-D6, 3x3 supercells) & JSON archives
│   └── figures/             # figV1–figV45b PNGs
└── paper/                   # Nature Communications submission pipeline
    ├── __init__.py
    ├── nature_style.py      # Nature Communications 180 mm vector/600 DPI Arial TrueType styling
    ├── build_nature_figures.py # Generates pure submission-grade Fig1–Fig6 (.pdf local + .png 600 DPI)
    ├── build_device_gallery.py # Generates complete 50x50 CAD blueprints, photomasks & 5x zooms (FigS1–S3)
    ├── build_all6_microstructure_schematic.py # Single-sheet all-6 microstructure schematic with 6x zooms & icons
    ├── build_seven_micropillar_legend.py    # Minimalist 1x7 vector legend of the 7 real solid micropillar families
    ├── build_paper_flowchart.py             # 5-stage conceptual flowchart of the entire paper logic & workflow
    ├── generate_latex_tables.py # Automated JSON -> booktabs LaTeX tables (Tables 1–2 & S1–S4)
    ├── manuscript.tex       # Complete submission-ready English Nature Communications manuscript
    ├── supplementary.tex    # Complete English Supplementary Information (Notes S1–S8, Tables S1–S4, Figs S1–S3)
    ├── references.bib       # 23 DOI-verified BibTeX citations
    ├── tables/              # Auto-generated booktabs LaTeX tables (table1–2, tableS1–S4)
    └── figures/             # Fig1–Fig6, FigS1–FigS3 & devices/device_01..06 (PNG tracked; local PDFs gitignored)
```

</details>
